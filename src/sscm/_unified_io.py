"""Unified `sscm.read` and `O(1 chunk)` streaming `sscm.write` across `.h5ad`, `.zarr`, and `.sscm`.

Implements:
- `sscm.read(path, *, backed=False, obs_cols=None, elem=None, verify_checksum=True, validate=False)`:
  - `backed=False`: loads `.h5ad` / `.zarr` into `AnnData` (streaming raw CSR/CSC/dense `X` directly into
    `SSCMMatrix` in `O(1 chunk)` RAM without uncompressed CSR inflation, reading only requested `obs_cols`
    when specified, and preserving shared-`Store` deduplication across `X` & `layers`), or loads `.sscm` /
    bare matrix groups / `elem="..."` targets directly into `SSCMMatrix` without requiring `anndata` or `pandas`.
  - `backed=True`: opens `BackedAnnData` or `BackedSSCMMatrix` with `0` matrix payload bytes read on open.
- `sscm.write(path, data, *, overwrite=False, convert_layers=True, codec_preset="balanced", tile_height=None, row_order=None, streaming=None, chunk_rows=32768, validate=False, ...)`:
  - Crash-safe atomic sibling temporary write + `os.replace` across `.h5ad`, `.zarr`, and `.sscm`.
  - True `O(1 chunk)` streaming payload sinks for HDF5, Zarr (`32 MiB` direct chunk files), and `.sscm`
    (`data.bin` with 64B zero tail for zero-copy `mmap` + `aux.bin`).
  - Mixed-source compressed transcoding (`M.scan_store_subset` + `M.transcode_rows` with zero CSR expansion
    on existing SSCM sources) combined seamlessly with CSR/CSC/dense chunk streaming and `inner`/`outer`
    feature (`var`) & cell (`obs`) alignment.
  - Physical `row_order` storage permutation (preserving logical row indexing) and statistically exact
    uniform `PCG64` Fisher-Yates write-time row shuffle (`shuffle=True, seed=0`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any, BinaryIO, Literal, overload
import uuid

import numpy as np
import scipy.sparse as sp

from ._backed import (
    BackedAnnData,
    BackedSSCMMatrix,
    _BackedCSRChunkIterable,
    _inspect_sscm_dir_meta,
    _is_sscm_dir,
    _read_dataframe_subset,
    _read_sscm_dir_elem,
    _read_sscm_dir_rows,
)
from ._io import (
    ENCODING_TYPE,
    ENCODING_VERSION,
    _ZARR_CHUNK_BYTES,
    _choose_h5_stream_chunk_bytes,
    _create_subgroup,
    _deserialize_pipeline_group,
    _ensure_anndata_support,
    _is_zarr_group,
    _resolve_local_zarr_node_dir,
    _write_array,
    _write_exact_to_handle,
    _write_single_pipeline,
    _zarr_create_u8_1d,
    _zarr_v3_u8_create_kwargs,
    read_elem,
    read_rows,
    write_elem,
)
from ._lib import HEADER_BYTES, PAD_BYTES, M, NonCountInputError
from ._matrix import SSCMMatrix, _MultiPipelineState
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
from ._transforms import (
    OP_COLMUL,
    CompositeOffset,
    GroupOffset,
    LowRankOffset,
    NonzeroOp,
    OffsetTerm,
    TransformPipeline,
    _ro_f64,
    coalesce_stacked_pipelines,
)
from ._writer import (
    _COUNT_ADVICE,
    _fsync_dir_best_effort,
    _grid_row_stats_from_row_arrays,
    _prep_csr_buffers,
    _resolve_in_data,
    _validate_row_order,
    _write_file_fsync,
)


class _DefaultPresetStr(str):
    """`str` subclass equal to `'balanced'` so `sscm.write` knows whether `codec_preset` was explicitly passed."""


_DEFAULT_BALANCED: Any = _DefaultPresetStr("balanced")


# ---------------------------------------------------------------------------
# Container Kind Helpers & Unified `sscm.read`
# ---------------------------------------------------------------------------


def _is_zarr_path(p: Path) -> bool:
    return p.suffix == ".zarr" or (
        p.is_dir() and ((p / "zarr.json").exists() or (p / ".zgroup").exists() or (p / ".zarray").exists())
    )


def _is_bare_matrix_group(grp: Any) -> bool:
    enc = str(grp.attrs.get("encoding-type", ""))
    if enc in (ENCODING_TYPE, "csr_matrix", "csr", "csc_matrix", "csc"):
        return True
    if enc == "anndata":
        return False
    if not hasattr(grp, "keys"):
        return hasattr(grp, "shape") and len(getattr(grp, "shape", ())) == 2
    keys = set(grp.keys())
    if ("data" in keys and "aux" in keys) and "obs" not in keys and "var" not in keys:
        return True
    if ("data" in keys and "indices" in keys and "indptr" in keys) and "obs" not in keys and "var" not in keys:
        return True
    return False


def _compact_anndata_sscm_inplace(
    adata: Any,
    *,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
) -> None:
    """Ensure `adata.X`, `adata.layers`, and `adata.raw.X` hold self-owned `SSCMMatrix` buffers."""
    try:
        x = adata.X
        if isinstance(x, SSCMMatrix) and (
            codec_preset is not None
            or (tile_height is not None and x._store.tile_height != int(tile_height))
            or x.is_view
            or type(x) is not SSCMMatrix
        ):
            adata.X = SSCMMatrix.copy(x, codec_preset=codec_preset, tile_height=tile_height)
    except Exception:
        pass
    try:
        for k in list(adata.layers.keys()):
            v = adata.layers[k]
            if isinstance(v, SSCMMatrix) and (
                codec_preset is not None
                or (tile_height is not None and v._store.tile_height != int(tile_height))
                or v.is_view
                or type(v) is not SSCMMatrix
            ):
                adata.layers[k] = SSCMMatrix.copy(v, codec_preset=codec_preset, tile_height=tile_height)
    except Exception:
        pass
    try:
        raw = adata.raw
        if raw is not None and getattr(raw, "_X", None) is not None:
            rx = raw._X
            if isinstance(rx, SSCMMatrix) and (
                codec_preset is not None
                or (tile_height is not None and rx._store.tile_height != int(tile_height))
                or rx.is_view
                or type(rx) is not SSCMMatrix
            ):
                raw._X = SSCMMatrix.copy(rx, codec_preset=codec_preset, tile_height=tile_height)
    except Exception:
        pass


def _read_elem_only(
    src: Any,
    elem_clean: str,
    *,
    backed: bool,
    verify_checksum: bool,
    validate: bool,
) -> SSCMMatrix | BackedSSCMMatrix:
    """Open a single matrix element directly without importing `anndata` or `pandas`."""
    if isinstance(src, BackedAnnData):
        if elem_clean in ("", "X"):
            if src.X is None:
                raise KeyError("Element 'X' is None in BackedAnnData")
            return src.X if backed else src.X.to_memory()
        if elem_clean.startswith("layers/"):
            lk = elem_clean.split("/", 1)[1]
            bm = src.layers[lk]
            return bm if backed else bm.to_memory()
        if elem_clean == "raw/X" and src.raw is not None and src.raw.X is not None:
            return src.raw.X if backed else src.raw.X.to_memory()
        raise KeyError(f"Unsupported matrix elem={elem_clean!r} on BackedAnnData")

    if isinstance(src, BackedSSCMMatrix):
        if elem_clean not in ("", "X"):
            raise KeyError(f"Element {elem_clean!r} not found on bare BackedSSCMMatrix")
        return src if backed else src.to_memory()

    if isinstance(src, (str, os.PathLike)):
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"No such file or directory: {p}")
        if _is_sscm_dir(p):
            if elem_clean not in ("", "X"):
                raise KeyError(f"Element {elem_clean!r} not found in standalone '.sscm' directory {p}")
            if backed:
                return BackedSSCMMatrix._from_path_or_group(p, verify_checksum=verify_checksum, validate=validate)
            return _read_sscm_dir_elem(p, verify_checksum=verify_checksum, validate=validate)

        if _is_zarr_path(p):
            import zarr

            if (p / ".zarray").is_file():
                if elem_clean:
                    raise KeyError(f"Element {elem_clean!r} not found in bare Zarr array {p}")
                arr = zarr.open_array(str(p), mode="r")
                bv = BackedSSCMMatrix._from_path_or_group(arr, verify_checksum=verify_checksum, validate=validate)
                return bv if backed else bv.to_memory()
            root = zarr.open_group(str(p), mode="r")
            if elem_clean and elem_clean not in root:
                raise KeyError(f"Element {elem_clean!r} not found in {p}")
            if backed:
                return BackedSSCMMatrix._from_path_or_group(
                    p, elem_path=elem_clean, verify_checksum=verify_checksum, validate=validate
                )
            target = root[elem_clean] if elem_clean else root
            enc = str(target.attrs.get("encoding-type", ""))
            if enc == ENCODING_TYPE or (not enc and hasattr(target, "keys") and "data" in target and "aux" in target):
                return read_elem(target, verify_checksum=verify_checksum, validate=validate)
            return BackedSSCMMatrix._from_path_or_group(
                p, elem_path=elem_clean, verify_checksum=verify_checksum, validate=validate
            ).to_memory()

        import h5py

        with h5py.File(p, "r") as f:
            if elem_clean and elem_clean not in f:
                raise KeyError(f"Element {elem_clean!r} not found in {p}")
            if not backed:
                target = f[elem_clean] if elem_clean else f
                enc = str(target.attrs.get("encoding-type", ""))
                if enc == ENCODING_TYPE or (
                    not enc and hasattr(target, "keys") and "data" in target and "aux" in target
                ):
                    return read_elem(target, verify_checksum=verify_checksum, validate=validate)
        bv = BackedSSCMMatrix._from_path_or_group(
            p, elem_path=elem_clean, verify_checksum=verify_checksum, validate=validate
        )
        return bv if backed else bv.to_memory()

    # Open HDF5 / Zarr group or dataset
    if elem_clean:
        if not hasattr(src, "__contains__") or elem_clean not in src:
            raise KeyError(f"Element {elem_clean!r} not found in open group")
        target = src[elem_clean]
    else:
        target = src

    if backed:
        return BackedSSCMMatrix._from_path_or_group(target, verify_checksum=verify_checksum, validate=validate)
    enc = str(getattr(target, "attrs", {}).get("encoding-type", ""))
    if enc == ENCODING_TYPE or (not enc and hasattr(target, "keys") and "data" in target and "aux" in target):
        return read_elem(target, verify_checksum=verify_checksum, validate=validate)
    return BackedSSCMMatrix._from_path_or_group(
        target, verify_checksum=verify_checksum, validate=validate
    ).to_memory()


def _read_anndata_from_open_root(
    root: Any,
    *,
    path_for_stream: Path | None,
    kind: str,
    obs_cols: Sequence[str] | None = None,
    verify_checksum: bool = True,
    validate: bool = False,
) -> Any:
    _ensure_anndata_support()
    import anndata as ad

    x_needs_stream = False
    if "X" in root:
        x_enc = str(root["X"].attrs.get("encoding-type", ""))
        if x_enc != ENCODING_TYPE:
            x_needs_stream = True

    layers_need_stream: set[str] = set()
    if "layers" in root:
        for lk in root["layers"].keys():
            l_enc = str(root["layers"][lk].attrs.get("encoding-type", ""))
            if l_enc != ENCODING_TYPE:
                layers_need_stream.add(str(lk))

    if (
        not x_needs_stream
        and not layers_need_stream
        and path_for_stream is not None
        and obs_cols is None
        and verify_checksum
        and not validate
    ):
        return ad.read_h5ad(path_for_stream) if kind == "h5" else ad.read_zarr(path_for_stream)

    src_target: Any = path_for_stream if path_for_stream is not None else root
    x_val: Any = None
    if "X" in root:
        if x_needs_stream:
            x_val = BackedSSCMMatrix._from_path_or_group(
                src_target, elem_path="X", verify_checksum=verify_checksum, validate=validate
            ).to_memory()
        else:
            x_val = read_elem(root["X"], verify_checksum=verify_checksum, validate=validate)

    import pandas as pd

    def _safe_read_df(key: str, fallback_len: int, subset_cols: Sequence[str] | None = None) -> Any:
        if key not in root:
            if subset_cols:
                raise KeyError(f"obs_cols {list(subset_cols)!r} requested, but container has no {key!r} table")
            return pd.DataFrame(index=[str(i) for i in range(fallback_len)])
        if subset_cols is not None:
            return _read_dataframe_subset(root[key], subset_cols, fallback_len)
        try:
            return ad.io.read_elem(root[key])
        except Exception:
            g = root[key]
            if hasattr(g, "keys") and "_index" in g:
                idx_raw = np.asarray(g["_index"][:])
                idx = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in idx_raw]
                return pd.DataFrame(index=idx)
            return pd.DataFrame(index=[str(i) for i in range(fallback_len)])

    n_obs_guess = int(x_val.shape[0]) if x_val is not None else 0
    n_var_guess = int(x_val.shape[1]) if x_val is not None else 0
    obs = _safe_read_df("obs", n_obs_guess, subset_cols=obs_cols)
    var = _safe_read_df("var", n_var_guess)
    uns = ad.io.read_elem(root["uns"]) if "uns" in root else {}
    obsm = ad.io.read_elem(root["obsm"]) if "obsm" in root else {}
    varm = ad.io.read_elem(root["varm"]) if "varm" in root else {}
    obsp = ad.io.read_elem(root["obsp"]) if "obsp" in root else {}
    varp = ad.io.read_elem(root["varp"]) if "varp" in root else {}

    layers: dict[str, Any] = {}
    if "layers" in root:
        lgrp = root["layers"]
        for lk in lgrp.keys():
            lk_s = str(lk)
            if lk_s not in layers_need_stream:
                layers[lk_s] = read_elem(lgrp[lk_s], verify_checksum=verify_checksum, validate=validate)
            else:
                try:
                    layers[lk_s] = BackedSSCMMatrix._from_path_or_group(
                        src_target,
                        elem_path=f"layers/{lk_s}",
                        verify_checksum=verify_checksum,
                        validate=validate,
                    ).to_memory()
                except NonCountInputError:
                    layers[lk_s] = ad.io.read_elem(lgrp[lk_s])

    adata = ad.AnnData(
        X=x_val,
        obs=obs,
        var=var,
        uns=uns,
        obsm=obsm,
        varm=varm,
        obsp=obsp,
        varp=varp,
        layers=layers,
    )
    if "raw" in root:
        try:
            adata.raw = ad.io.read_elem(root["raw"])
        except Exception:
            pass
    return adata


@overload
def read(
    path: Any,
    *,
    backed: Literal[False] = ...,
    obs_cols: Sequence[str] | None = ...,
    elem: str,
    verify_checksum: bool = ...,
    validate: bool = ...,
) -> SSCMMatrix: ...


@overload
def read(
    path: Any,
    *,
    backed: Literal[True],
    obs_cols: Sequence[str] | None = ...,
    elem: str,
    verify_checksum: bool = ...,
    validate: bool = ...,
) -> BackedSSCMMatrix: ...


@overload
def read(
    path: Any,
    *,
    backed: Literal[False] = ...,
    obs_cols: Sequence[str] | None = ...,
    elem: None = ...,
    verify_checksum: bool = ...,
    validate: bool = ...,
) -> Any: ...


@overload
def read(
    path: Any,
    *,
    backed: Literal[True],
    obs_cols: Sequence[str] | None = ...,
    elem: None = ...,
    verify_checksum: bool = ...,
    validate: bool = ...,
) -> BackedAnnData | BackedSSCMMatrix: ...


def read(
    path: Any,
    *,
    backed: bool = False,
    obs_cols: Sequence[str] | None = None,
    elem: str | None = None,
    verify_checksum: bool = True,
    validate: bool = False,
) -> Any:
    """Read an `.h5ad`, `.zarr`, `.sscm` directory, or open HDF5/Zarr group (`backed=False` or `backed=True`)."""
    if elem is not None:
        if obs_cols is not None:
            raise ValueError("obs_cols cannot be combined with elem=... (matrix elements have no 'obs' table)")
        elem_clean = str(elem).strip("/")
        return _read_elem_only(
            path,
            elem_clean,
            backed=backed,
            verify_checksum=verify_checksum,
            validate=validate,
        )

    if isinstance(path, BackedSSCMMatrix):
        if obs_cols is not None:
            raise ValueError("obs_cols is not supported on a bare BackedSSCMMatrix")
        return path if backed else path.to_memory()

    if isinstance(path, BackedAnnData):
        if backed:
            if obs_cols is not None:
                _ = path.obs[list(obs_cols)]
            return path
        ad_mem = path.to_memory()
        if obs_cols is not None:
            ad_mem.obs = ad_mem.obs.loc[:, list(obs_cols)].copy()
        return ad_mem

    if isinstance(path, (str, os.PathLike)):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"No such file or directory: {p}")

        if _is_sscm_dir(p):
            if obs_cols is not None:
                raise ValueError("obs_cols is not supported for standalone '.sscm' matrix directories")
            if backed:
                return BackedSSCMMatrix._from_path_or_group(p, verify_checksum=verify_checksum, validate=validate)
            return _read_sscm_dir_elem(p, verify_checksum=verify_checksum, validate=validate)

        if _is_zarr_path(p):
            import zarr

            if (p / ".zarray").is_file():
                if obs_cols is not None:
                    raise ValueError("obs_cols is not supported for bare Zarr arrays")
                arr = zarr.open_array(str(p), mode="r")
                bv = BackedSSCMMatrix._from_path_or_group(arr, verify_checksum=verify_checksum, validate=validate)
                return bv if backed else bv.to_memory()
            root = zarr.open_group(str(p), mode="r")
            if _is_bare_matrix_group(root):
                if obs_cols is not None:
                    raise ValueError("obs_cols is not supported for bare matrix Zarr groups")
                if backed:
                    return BackedSSCMMatrix._from_path_or_group(p, verify_checksum=verify_checksum, validate=validate)
                enc = str(root.attrs.get("encoding-type", ENCODING_TYPE))
                return (
                    read_elem(root, verify_checksum=verify_checksum, validate=validate)
                    if enc == ENCODING_TYPE
                    else BackedSSCMMatrix._from_path_or_group(
                        p, verify_checksum=verify_checksum, validate=validate
                    ).to_memory()
                )
            if backed:
                return BackedAnnData._from_path_or_group(
                    p, obs_cols=obs_cols, verify_checksum=verify_checksum, validate=validate
                )
            return _read_anndata_from_open_root(
                root,
                path_for_stream=p,
                kind="zarr",
                obs_cols=obs_cols,
                verify_checksum=verify_checksum,
                validate=validate,
            )

        import h5py

        with h5py.File(p, "r") as f:
            is_bare = _is_bare_matrix_group(f)
            if is_bare and obs_cols is not None:
                raise ValueError("obs_cols is not supported for bare matrix HDF5 files")
            if is_bare and not backed:
                enc = str(f.attrs.get("encoding-type", ENCODING_TYPE))
                return (
                    read_elem(f, verify_checksum=verify_checksum, validate=validate)
                    if enc == ENCODING_TYPE
                    else BackedSSCMMatrix._from_path_or_group(
                        p, verify_checksum=verify_checksum, validate=validate
                    ).to_memory()
                )
            if not is_bare and not backed:
                return _read_anndata_from_open_root(
                    f,
                    path_for_stream=p,
                    kind="h5",
                    obs_cols=obs_cols,
                    verify_checksum=verify_checksum,
                    validate=validate,
                )

        if is_bare:
            return BackedSSCMMatrix._from_path_or_group(p, verify_checksum=verify_checksum, validate=validate)
        return BackedAnnData._from_path_or_group(
            p, obs_cols=obs_cols, verify_checksum=verify_checksum, validate=validate
        )

    # Already-open h5py.Group / zarr.Group / Dataset / Array
    if _is_bare_matrix_group(path):
        if obs_cols is not None:
            raise ValueError("obs_cols is not supported for bare matrix groups")
        if backed:
            return BackedSSCMMatrix._from_path_or_group(path, verify_checksum=verify_checksum, validate=validate)
        enc = str(path.attrs.get("encoding-type", ""))
        if enc == ENCODING_TYPE or (not enc and hasattr(path, "keys") and "data" in path and "aux" in path):
            return read_elem(path, verify_checksum=verify_checksum, validate=validate)
        return BackedSSCMMatrix._from_path_or_group(
            path, verify_checksum=verify_checksum, validate=validate
        ).to_memory()

    if backed:
        return BackedAnnData._from_path_or_group(
            path, obs_cols=obs_cols, verify_checksum=verify_checksum, validate=validate
        )
    kind = "zarr" if _is_zarr_group(path) else "h5"
    return _read_anndata_from_open_root(
        path,
        path_for_stream=None,
        kind=kind,
        obs_cols=obs_cols,
        verify_checksum=verify_checksum,
        validate=validate,
    )


# ---------------------------------------------------------------------------
# Streaming `O(1 chunk)` Payload Sinks (`.h5ad`, `.zarr`, `.sscm`)
# ---------------------------------------------------------------------------


def _serialize_pipeline_to_group(
    grp: Any,
    out_dt: np.dtype,
    pipe: TransformPipeline | None = None,
    multi: _MultiPipelineState | None = None,
) -> None:
    p_grp = _create_subgroup(grp, "pipeline")
    if multi is not None:
        p_grp.attrs["n_pipes"] = int(multi.n_pipes)
        _write_array(p_grp, "pipe_of_row", multi.pipe_of_row)
        for pid in range(multi.n_pipes):
            sub_p = _create_subgroup(p_grp, f"pipe_{pid}")
            _write_single_pipeline(sub_p, multi.pipes[pid])
            _write_array(sub_p, "formula_rows", multi.formula_out_rows[pid])
    else:
        p_grp.attrs["n_pipes"] = 1
        eff_pipe = TransformPipeline(dtype=out_dt) if pipe is None else pipe
        _write_single_pipeline(p_grp, eff_pipe)


class _H5StreamSink:
    """Streams compressed SSCM payload chunks directly into an HDF5 group in `O(1 chunk)` RAM."""

    def __init__(self, parent_or_grp: Any, key: str | None, *, single_chunk_hint: bool = False) -> None:
        self._parent = parent_or_grp
        self._key = key
        if key is not None:
            if key in parent_or_grp:
                del parent_or_grp[key]
            self.grp = parent_or_grp.create_group(key)
        else:
            self.grp = parent_or_grp
        self.single_chunk_hint = bool(single_chunk_hint)
        self.ds_data: Any = None
        self.h5_chunk_sz = 0
        self.flushed = 0
        self.stage: np.ndarray | None = None
        self.stage_len = HEADER_BYTES
        self.single_pay: bytes | None = None

    def close_on_error(self) -> None:
        self.stage = None
        self.single_pay = None
        if self._key is not None and self._key in self._parent:
            try:
                del self._parent[self._key]
            except Exception:
                pass

    def write(self, pay: Any, est_payload: int) -> None:
        mv = memoryview(pay).cast("B")
        plen = len(mv)
        if plen == 0:
            return
        if self.single_chunk_hint and self.ds_data is None and self.single_pay is None:
            self.single_pay = bytes(mv)
            return
        if self.ds_data is None:
            est_tot = HEADER_BYTES + max(
                est_payload, plen + (len(self.single_pay) if self.single_pay is not None else 0)
            )
            self.h5_chunk_sz = _choose_h5_stream_chunk_bytes(est_tot)
            self.stage = np.zeros(self.h5_chunk_sz, dtype=np.uint8)
            self.stage_len = HEADER_BYTES
            self.ds_data = self.grp.create_dataset(
                "data", shape=(HEADER_BYTES,), maxshape=(None,), chunks=(self.h5_chunk_sz,), dtype=np.uint8
            )
            if self.single_pay is not None:
                prev = self.single_pay
                self.single_pay = None
                self._append_aligned(memoryview(prev))
        self._append_aligned(mv)

    def _append_aligned(self, mv: memoryview) -> None:
        assert self.stage is not None
        st_mv = memoryview(self.stage)
        pos = 0
        rem = len(mv)
        if self.stage_len > 0:
            need = self.h5_chunk_sz - self.stage_len
            if rem < need:
                st_mv[self.stage_len : self.stage_len + rem] = mv
                self.stage_len += rem
                return
            st_mv[self.stage_len :] = mv[:need]
            new_end = self.flushed + self.h5_chunk_sz
            self.ds_data.resize((new_end,))
            self.ds_data[self.flushed : new_end] = self.stage
            self.flushed = new_end
            self.stage_len = 0
            pos += need
            rem -= need
        full_blocks = (rem // self.h5_chunk_sz) * self.h5_chunk_sz
        if full_blocks > 0:
            new_end = self.flushed + full_blocks
            self.ds_data.resize((new_end,))
            self.ds_data[self.flushed : new_end] = np.frombuffer(mv[pos : pos + full_blocks], dtype=np.uint8)
            self.flushed = new_end
            pos += full_blocks
            rem -= full_blocks
        if rem > 0:
            st_mv[:rem] = mv[pos:]
            self.stage_len = rem

    def finalize(
        self,
        hdr_bytes: Any,
        aux_bytes: Any,
        *,
        shape: tuple[int, int],
        out_dt: np.dtype,
        transposed: bool = False,
        pipe: TransformPipeline | None = None,
        multi: _MultiPipelineState | None = None,
    ) -> None:
        hdr_mv = memoryview(hdr_bytes).cast("B")
        aux_mv = memoryview(aux_bytes).cast("B")
        if self.ds_data is None:
            if self.single_pay is None:
                self.grp.create_dataset("data", data=np.frombuffer(hdr_mv, dtype=np.uint8))
            else:
                total_len = HEADER_BYTES + len(self.single_pay)
                ds_c = self.grp.create_dataset("data", shape=(total_len,), dtype=np.uint8)
                ds_c[:HEADER_BYTES] = np.frombuffer(hdr_mv, dtype=np.uint8)
                ds_c[HEADER_BYTES:] = np.frombuffer(self.single_pay, dtype=np.uint8)
                self.single_pay = None
        else:
            if self.stage is not None and self.stage_len > 0:
                new_end = self.flushed + self.stage_len
                self.ds_data.resize((new_end,))
                self.ds_data[self.flushed : new_end] = self.stage[: self.stage_len]
                self.flushed = new_end
            self.stage = None
            self.ds_data[:HEADER_BYTES] = np.frombuffer(hdr_mv, dtype=np.uint8)

        self.grp.create_dataset("aux", data=np.frombuffer(aux_mv, dtype=np.uint8))
        self.grp.attrs["encoding-type"] = ENCODING_TYPE
        self.grp.attrs["encoding-version"] = ENCODING_VERSION
        self.grp.attrs["shape"] = [shape[1], shape[0]] if transposed else [shape[0], shape[1]]
        self.grp.attrs["dtype"] = str(out_dt)
        self.grp.attrs["transposed"] = bool(transposed)
        _serialize_pipeline_to_group(self.grp, out_dt, pipe=pipe, multi=multi)


class _ZarrStreamSink:
    """Streams compressed SSCM payload chunks directly into local `32 MiB` Zarr chunk files with `0 B` buffer accumulation."""

    def __init__(self, parent_or_grp: Any, key: str | None) -> None:
        self._parent = parent_or_grp
        self._key = key
        if key is not None:
            if key in parent_or_grp:
                del parent_or_grp[key]
            self.grp = parent_or_grp.create_group(key)
        else:
            self.grp = parent_or_grp

        grp_dir = _resolve_local_zarr_node_dir(self.grp)
        if grp_dir is None:
            raise ValueError("Streaming Zarr write requires a local DirectoryStore / LocalStore")
        self.grp_dir = grp_dir
        self.tmp_chunks_dir = grp_dir / f".sscm_chunks_tmp_{uuid.uuid4().hex[:8]}"
        self.tmp_chunks_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_cap = _ZARR_CHUNK_BYTES
        self.cur_idx = 0
        self.cur_pos = HEADER_BYTES
        self.total_len = HEADER_BYTES
        self._fh: BinaryIO | None = open(self.tmp_chunks_dir / "0", "wb")  # noqa: SIM115
        self._fh.write(bytes(HEADER_BYTES))

    def close_on_error(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if self.tmp_chunks_dir.exists():
            shutil.rmtree(self.tmp_chunks_dir, ignore_errors=True)
        if self._key is not None and self._key in self._parent:
            try:
                del self._parent[self._key]
            except Exception:
                pass

    def write(self, pay: Any, est_payload: int) -> None:
        del est_payload
        mv = memoryview(pay).cast("B")
        rem = len(mv)
        if rem == 0:
            return
        pos = 0
        while rem > 0:
            if self._fh is None:
                self._fh = open(self.tmp_chunks_dir / str(self.cur_idx), "wb")  # noqa: SIM115
                self.cur_pos = 0
            space = self.chunk_cap - self.cur_pos
            take = min(rem, space)
            _write_exact_to_handle(self._fh, mv[pos : pos + take])
            self.cur_pos += take
            self.total_len += take
            pos += take
            rem -= take
            if self.cur_pos == self.chunk_cap:
                self._fh.close()
                self._fh = None
                self.cur_idx += 1
                self.cur_pos = 0

    def finalize(
        self,
        hdr_bytes: Any,
        aux_bytes: Any,
        *,
        shape: tuple[int, int],
        out_dt: np.dtype,
        transposed: bool = False,
        pipe: TransformPipeline | None = None,
        multi: _MultiPipelineState | None = None,
    ) -> None:
        import zarr

        hdr_mv = memoryview(hdr_bytes).cast("B")
        aux_mv = memoryview(aux_bytes).cast("B")

        if self._fh is not None:
            if self.cur_idx > 0 and 0 < self.cur_pos < self.chunk_cap:
                pad_rem = self.chunk_cap - self.cur_pos
                z_blk = bytes(min(pad_rem, 1 << 20))
                z_mv = memoryview(z_blk)
                while pad_rem > 0:
                    step = min(pad_rem, len(z_blk))
                    _write_exact_to_handle(self._fh, z_mv[:step])
                    pad_rem -= step
            self._fh.close()
            self._fh = None

        with open(self.tmp_chunks_dir / "0", "r+b") as fh0:
            fh0.seek(0)
            _write_exact_to_handle(fh0, hdr_mv)

        n_written_chunks = (self.total_len + self.chunk_cap - 1) // self.chunk_cap
        eff_chunk = max(1, self.total_len) if n_written_chunks <= 1 else self.chunk_cap

        z_major = int(str(getattr(zarr, "__version__", "2")).split(".")[0])
        if z_major >= 3:
            self.grp.create_array(
                "data",
                shape=(self.total_len,),
                chunks=(eff_chunk,),
                dtype="uint8",
                **_zarr_v3_u8_create_kwargs(self.grp),
                overwrite=True,
            )
        else:
            self.grp.create_dataset(
                "data", shape=(self.total_len,), chunks=(eff_chunk,), dtype="uint8", compressor=None, overwrite=True
            )

        data_dir = self.grp_dir / "data"
        if (data_dir / "zarr.json").is_file():
            c_dir = data_dir / "c"
            if c_dir.exists():
                shutil.rmtree(c_dir)
            os.replace(self.tmp_chunks_dir, c_dir)
        else:
            for p_chunk in self.tmp_chunks_dir.iterdir():
                os.replace(p_chunk, data_dir / p_chunk.name)
            shutil.rmtree(self.tmp_chunks_dir, ignore_errors=True)

        _zarr_create_u8_1d(self.grp, "aux", aux_mv, chunk_len=_ZARR_CHUNK_BYTES)
        self.grp.attrs["sscm_store_uid"] = uuid.uuid4().hex
        self.grp.attrs["encoding-type"] = ENCODING_TYPE
        self.grp.attrs["encoding-version"] = ENCODING_VERSION
        self.grp.attrs["shape"] = [shape[1], shape[0]] if transposed else [shape[0], shape[1]]
        self.grp.attrs["dtype"] = str(out_dt)
        self.grp.attrs["transposed"] = bool(transposed)
        _serialize_pipeline_to_group(self.grp, out_dt, pipe=pipe, multi=multi)


class _SscmDirStreamSink:
    """Streams compressed SSCM payload chunks directly into `target_dir / 'data.bin'` (+64B zero tail for `mmap`)."""

    def __init__(self, target_dir: Path) -> None:
        self.target_dir = target_dir
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.data_path = self.target_dir / "data.bin"
        self._fh: BinaryIO | None = open(self.data_path, "w+b")  # noqa: SIM115
        self._fh.write(bytes(HEADER_BYTES))

    def close_on_error(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def write(self, pay: Any, est_payload: int) -> None:
        del est_payload
        mv = memoryview(pay).cast("B")
        if len(mv) == 0:
            return
        assert self._fh is not None
        _write_exact_to_handle(self._fh, mv)

    def finalize(
        self,
        hdr_bytes: Any,
        aux_bytes: Any,
        *,
        shape: tuple[int, int],
        out_dt: np.dtype,
        transposed: bool = False,
        pipe: TransformPipeline | None = None,
        multi: _MultiPipelineState | None = None,
    ) -> None:
        assert self._fh is not None
        hdr_mv = memoryview(hdr_bytes).cast("B")
        aux_mv = memoryview(aux_bytes).cast("B")

        self._fh.write(bytes(PAD_BYTES))
        self._fh.seek(0)
        _write_exact_to_handle(self._fh, hdr_mv)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        self._fh = None

        _write_file_fsync(self.target_dir / "aux.bin", aux_mv)
        logical_shape = [shape[1], shape[0]] if transposed else [shape[0], shape[1]]
        meta = {
            "encoding-type": ENCODING_TYPE,
            "encoding-version": ENCODING_VERSION,
            "shape": logical_shape,
            "dtype": str(out_dt),
            "transposed": bool(transposed),
        }
        (self.target_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        need_pipe = multi is not None or (
            pipe is not None
            and (len(pipe.ops) > 0 or pipe.r_post is not None or pipe.c_post is not None or pipe.offset is not None)
        )
        if need_pipe:
            import zarr

            p_grp = zarr.open_group(str(self.target_dir / "pipeline.zarr"), mode="w")
            if multi is not None:
                p_grp.attrs["n_pipes"] = int(multi.n_pipes)
                _write_array(p_grp, "pipe_of_row", multi.pipe_of_row)
                for pid in range(multi.n_pipes):
                    sub_p = _create_subgroup(p_grp, f"pipe_{pid}")
                    _write_single_pipeline(sub_p, multi.pipes[pid])
                    _write_array(sub_p, "formula_rows", multi.formula_out_rows[pid])
            else:
                assert pipe is not None
                p_grp.attrs["n_pipes"] = 1
                _write_single_pipeline(p_grp, pipe)

        _fsync_dir_best_effort(self.target_dir)


# ---------------------------------------------------------------------------
# Source Normalization & Streaming Window Adapters
# ---------------------------------------------------------------------------


def _is_pure_raw_sscm_pipeline_group(grp: Any) -> bool:
    if bool(grp.attrs.get("transposed", False)):
        return False
    if "pipeline" not in grp:
        return True
    p_grp = grp["pipeline"]
    if int(p_grp.attrs.get("n_pipes", 1)) != 1:
        return False
    if int(p_grp.attrs.get("n_ops", 0)) != 0:
        return False
    if bool(p_grp.attrs.get("has_r_post", False)) or bool(p_grp.attrs.get("has_c_post", False)):
        return False
    if bool(p_grp.attrs.get("has_offset", False)):
        return False
    return True


def _is_pure_raw_sscm_matrix(mat: SSCMMatrix) -> bool:
    return (
        not mat._T
        and mat._multi is None
        and len(mat._pipe.ops) == 0
        and mat._pipe.r_post is None
        and mat._pipe.c_post is None
        and mat._pipe.offset is None
    )


class _NormalizedSource:
    """Uniform descriptor for one input source in `sscm.write`."""

    def __init__(
        self,
        *,
        mode: Literal["sscm_ram", "sscm_disk", "csr_stream"],
        n_rows: int | None,
        n_cols: int | None,
        dtype: np.dtype | None,
        has_obs: bool = False,
        obs_getter: Callable[[], Any] | None = None,
        has_var: bool = False,
        var_getter: Callable[[], Any] | None = None,
        store: Store | None = None,
        row_idx: np.ndarray | None = None,
        col_idx: np.ndarray | None = None,
        backed_mat: BackedSSCMMatrix | None = None,
        csr_iter_fn: Callable[[int], Iterable[sp.spmatrix | sp.sparray]] | None = None,
        backed_adata: BackedAnnData | None = None,
        in_mem_adata: Any = None,
        in_mem_sscm: SSCMMatrix | None = None,
        raw_path: Path | None = None,
    ) -> None:
        self.mode = mode
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.dtype = dtype
        self.has_obs = has_obs
        self._obs_getter = obs_getter
        self.has_var = has_var
        self._var_getter = var_getter
        self.store = store
        self.row_idx = row_idx
        self.col_idx = col_idx
        self.backed_mat = backed_mat
        self.csr_iter_fn = csr_iter_fn
        self.backed_adata = backed_adata
        self.in_mem_adata = in_mem_adata
        self.in_mem_sscm = in_mem_sscm
        self.raw_path = raw_path
        self._cached_obs: Any = None
        self._cached_var: Any = None

    def get_obs(self) -> Any:
        if self._cached_obs is None and self._obs_getter is not None:
            self._cached_obs = self._obs_getter()
        return self._cached_obs

    def get_var(self) -> Any:
        if self._cached_var is None and self._var_getter is not None:
            self._cached_var = self._var_getter()
        return self._cached_var


def _normalize_single_source(raw: Any, *, multi_source: bool) -> _NormalizedSource:
    if isinstance(raw, (str, os.PathLike)):
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input source path does not exist: {p}")
        bv = read(p, backed=True)
        ns = _normalize_single_source(bv, multi_source=multi_source)
        ns.raw_path = p
        return ns

    if isinstance(raw, BackedAnnData):
        raw._check_open()
        bx = raw.X
        if bx is None:
            return _NormalizedSource(
                mode="csr_stream",
                n_rows=raw.n_obs,
                n_cols=raw.n_vars,
                dtype=np.dtype("float32"),
                has_obs=True,
                obs_getter=lambda r=raw: r.obs,
                has_var=True,
                var_getter=lambda r=raw: r.var,
                csr_iter_fn=lambda _step, r=raw: (sp.csr_array((r.n_obs, r.n_vars), dtype=np.int32),),
                backed_adata=raw,
            )
        ns = _normalize_single_source(bx, multi_source=multi_source)
        ns.has_obs = True
        ns._obs_getter = lambda r=raw: r.obs
        ns.has_var = True
        ns._var_getter = lambda r=raw: r.var
        ns.backed_adata = raw
        return ns

    if isinstance(raw, BackedSSCMMatrix):
        raw._check_open()
        spec = raw._spec
        R, C = raw.shape
        if spec.encoding == ENCODING_TYPE and not raw._T and not spec.base_transposed:
            is_pure = False
            if spec.kind == "sscm_dir":
                assert spec.path is not None
                _, _, bt, has_pipe = _inspect_sscm_dir_meta(spec.path)
                is_pure = (not bt) and (not has_pipe)
            elif spec.kind == "group":
                is_pure = _is_pure_raw_sscm_pipeline_group(spec.group)
            elif spec.kind == "h5":
                import h5py

                assert spec.path is not None
                with h5py.File(spec.path, "r") as f:
                    grp = f[spec.elem_path] if spec.elem_path else f
                    is_pure = _is_pure_raw_sscm_pipeline_group(grp)
            elif spec.kind == "zarr":
                import zarr

                assert spec.path is not None
                root = zarr.open_group(str(spec.path), mode="r")
                grp = root[spec.elem_path] if spec.elem_path else root
                is_pure = _is_pure_raw_sscm_pipeline_group(grp)

            if is_pure:
                return _NormalizedSource(
                    mode="sscm_disk",
                    n_rows=R,
                    n_cols=C,
                    dtype=raw.dtype,
                    row_idx=raw._row_idx,
                    col_idx=raw._col_idx,
                    backed_mat=raw,
                )

        if spec.encoding == ENCODING_TYPE:
            def _iter_piped_sscm(step: int, bm: BackedSSCMMatrix = raw) -> Iterator[sp.csr_matrix]:
                for chunk_m in bm.iter_chunks(chunk_rows=step):
                    if not chunk_m.is_nonnegative_integer():
                        raise NonCountInputError(
                            f"Cannot concatenate non-integer transformed SSCMMatrix into raw count store. {_COUNT_ADVICE}"
                        )
                    yield chunk_m.tocsr()

            return _NormalizedSource(
                mode="csr_stream",
                n_rows=R,
                n_cols=C,
                dtype=raw.dtype,
                csr_iter_fn=_iter_piped_sscm,
                backed_mat=raw,
            )

        return _NormalizedSource(
            mode="csr_stream",
            n_rows=R,
            n_cols=C,
            dtype=raw.dtype,
            csr_iter_fn=lambda step, bm=raw: _BackedCSRChunkIterable(bm, chunk_rows=step, reuse_buffers=True),
            backed_mat=raw,
        )

    if isinstance(raw, Store):
        raw._check_open()
        return _NormalizedSource(
            mode="sscm_ram",
            n_rows=raw.n_rows,
            n_cols=raw.n_cols,
            dtype=np.dtype("uint32"),
            store=raw,
        )

    if isinstance(raw, SSCMMatrix):
        raw._store._check_open()
        if _is_pure_raw_sscm_matrix(raw):
            return _NormalizedSource(
                mode="sscm_ram",
                n_rows=raw.shape[0],
                n_cols=raw.shape[1],
                dtype=raw.dtype,
                store=raw._store,
                row_idx=raw._row_idx,
                col_idx=raw._col_idx,
                in_mem_sscm=raw,
            )
        if multi_source and not raw.is_nonnegative_integer():
            raise NonCountInputError(
                f"Cannot concatenate non-integer transformed SSCMMatrix into raw count store. {_COUNT_ADVICE}"
            )

        def _iter_mem_sscm(step: int, m: SSCMMatrix = raw) -> Iterator[sp.csr_matrix]:
            R_m = m.shape[0]
            if R_m == 0:
                yield sp.csr_matrix(m.shape, dtype=m.dtype)
                return
            for r0 in range(0, R_m, step):
                yield m[r0 : min(r0 + step, R_m)].tocsr()

        return _NormalizedSource(
            mode="csr_stream",
            n_rows=raw.shape[0],
            n_cols=raw.shape[1],
            dtype=raw.dtype,
            csr_iter_fn=_iter_mem_sscm,
            in_mem_sscm=raw,
        )

    cls_mod = type(raw).__module__
    if cls_mod.startswith("anndata"):
        if raw.X is None:
            return _NormalizedSource(
                mode="csr_stream",
                n_rows=raw.n_obs,
                n_cols=raw.n_vars,
                dtype=np.dtype("float32"),
                has_obs=True,
                obs_getter=lambda a=raw: a.obs,
                has_var=True,
                var_getter=lambda a=raw: a.var,
                csr_iter_fn=lambda _step, a=raw: (sp.csr_array((a.n_obs, a.n_vars), dtype=np.int32),),
                in_mem_adata=raw,
            )
        ns = _normalize_single_source(raw.X, multi_source=multi_source)
        ns.has_obs = True
        ns._obs_getter = lambda a=raw: a.obs
        ns.has_var = True
        ns._var_getter = lambda a=raw: a.var
        ns.in_mem_adata = raw
        return ns

    if cls_mod.startswith(("h5py", "zarr")):
        bv = read(raw, backed=True)
        return _normalize_single_source(bv, multi_source=multi_source)

    if sp.issparse(raw):
        if raw.ndim != 2:
            raise ValueError(f"Expected 2D sparse matrix, got {raw.ndim}D")
        _, _ = _resolve_in_data(raw.data[:0] if raw.data.size else raw.data)
        csr_m = raw if raw.format == "csr" else raw.tocsr()
        R_s, C_s = int(csr_m.shape[0]), int(csr_m.shape[1])

        def _iter_sp(step: int, m: Any = csr_m) -> Iterator[Any]:
            if R_s == 0:
                yield m
                return
            for r0 in range(0, R_s, step):
                yield m[r0 : min(r0 + step, R_s)]

        return _NormalizedSource(
            mode="csr_stream",
            n_rows=R_s,
            n_cols=C_s,
            dtype=np.dtype(csr_m.dtype),
            csr_iter_fn=_iter_sp,
        )

    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise ValueError(f"Expected 2D dense array, got {raw.ndim}D with shape {raw.shape}")
        _, _ = _resolve_in_data(raw[:0, :0] if raw.size else raw)
        R_d, C_d = int(raw.shape[0]), int(raw.shape[1])

        def _iter_dn(step: int, a: np.ndarray = raw) -> Iterator[sp.csr_array]:
            if R_d == 0:
                yield sp.csr_array((0, C_d), dtype=a.dtype)
                return
            for r0 in range(0, R_d, step):
                yield sp.csr_array(a[r0 : min(r0 + step, R_d)])

        return _NormalizedSource(
            mode="csr_stream",
            n_rows=R_d,
            n_cols=C_d,
            dtype=np.dtype(raw.dtype),
            csr_iter_fn=_iter_dn,
        )

    if callable(raw) or isinstance(raw, Iterable):
        if isinstance(raw, Iterator):
            cached_chunks = list(raw)
            get_it: Callable[[], Iterable[Any]] = lambda: iter(cached_chunks)
        elif callable(raw):
            get_it = raw  # type: ignore[assignment]
        else:
            get_it = lambda: iter(raw)  # type: ignore[arg-type]

        return _NormalizedSource(
            mode="csr_stream",
            n_rows=None,
            n_cols=None,
            dtype=None,
            csr_iter_fn=lambda _step, gi=get_it: gi(),
        )

    raise TypeError(f"Unsupported source type {type(raw)!r} for sscm.write")


def _normalize_sources_arg(source: Any) -> list[_NormalizedSource]:
    if isinstance(source, (list, tuple)):
        if len(source) == 0:
            raise ValueError("source sequence must be non-empty")
        first = source[0]
        if isinstance(first, (list, tuple, np.ndarray)) and not isinstance(first, (str, bytes, os.PathLike)):
            arr_try = np.asarray(source)
            if arr_try.ndim == 2 and arr_try.dtype.kind in ("b", "i", "u", "f"):
                return [_normalize_single_source(arr_try, multi_source=False)]
        multi = len(source) > 1
        return [_normalize_single_source(item, multi_source=multi) for item in source]
    return [_normalize_single_source(source, multi_source=False)]


# ---------------------------------------------------------------------------
# Feature (`var`) & Cell (`obs`) Alignment Across Sources
# ---------------------------------------------------------------------------


def _align_var_and_cols(
    sources: list[_NormalizedSource],
    join: Literal["inner", "outer"],
) -> tuple[int | None, Any, list[np.ndarray | None]]:
    """Return `(G_out, out_var_df_or_None, per_source_col_maps)`."""
    K = len(sources)
    if K == 1:
        s0 = sources[0]
        out_var = s0.get_var().copy() if s0.has_var else None
        return s0.n_cols, out_var, [None]

    any_var = any(s.has_var for s in sources)
    if not any_var:
        cols_known = [s.n_cols for s in sources if s.n_cols is not None]
        if not cols_known:
            return None, None, [None] * K
        g0 = int(cols_known[0])
        for idx, s in enumerate(sources):
            if s.n_cols is not None and s.n_cols != g0:
                raise ValueError(
                    f"Source {idx} has {s.n_cols} columns, expected {g0} (pass AnnData / BackedAnnData with var_names for join={join!r})"
                )
        return g0, None, [None] * K

    named_indices = [i for i, s in enumerate(sources) if s.has_var]
    var_dfs_named = [sources[i].get_var() for i in named_indices]
    idx0 = var_dfs_named[0].index

    if all(vdf.index.equals(idx0) for vdf in var_dfs_named[1:]):
        out_idx = idx0
        out_var = var_dfs_named[0].copy()
    else:
        for i, vdf in zip(named_indices, var_dfs_named, strict=True):
            if not vdf.index.is_unique:
                raise ValueError(f"Source {i} has duplicate var_names; make var_names unique before joining")
        if join == "inner":
            out_idx = idx0
            for vdf in var_dfs_named[1:]:
                out_idx = out_idx.intersection(vdf.index, sort=False)
            shared_cols = [
                col
                for col in var_dfs_named[0].columns
                if all(
                    col in vdf.columns and var_dfs_named[0].loc[out_idx, col].equals(vdf.loc[out_idx, col])
                    for vdf in var_dfs_named[1:]
                )
            ]
            out_var = var_dfs_named[0].loc[out_idx, shared_cols].copy()
        elif join == "outer":
            out_idx = idx0
            for vdf in var_dfs_named[1:]:
                out_idx = out_idx.union(vdf.index)
            out_var = var_dfs_named[0].reindex(out_idx).copy()
            for vdf in var_dfs_named[1:]:
                out_var = out_var.combine_first(vdf.reindex(out_idx))
            out_var = out_var.reindex(out_idx)
        else:
            raise ValueError(f"join must be 'inner' or 'outer', got {join!r}")

    G_out = len(out_idx)
    col_maps: list[np.ndarray | None] = []
    for idx, s in enumerate(sources):
        if not s.has_var:
            if s.n_cols is None or s.n_cols != G_out:
                raise ValueError(
                    f"Source {idx} has {s.n_cols} columns without var_names, expected {G_out} to match target schema"
                )
            col_maps.append(None)
        else:
            vdf = s.get_var()
            if vdf.index.equals(out_idx):
                col_maps.append(None)
            else:
                cm = out_idx.get_indexer(vdf.index).astype(np.int32)
                if len(cm) == G_out and np.array_equal(cm, np.arange(G_out, dtype=np.int32)):
                    col_maps.append(None)
                else:
                    col_maps.append(np.ascontiguousarray(cm, dtype=np.int32))
    return G_out, out_var, col_maps


def _build_concat_obs(
    sources: list[_NormalizedSource],
    row_counts: list[int],
    join: Literal["inner", "outer"],
    order: np.ndarray | None,
) -> Any:
    import pandas as pd

    if len(sources) == 1:
        if sources[0].has_obs:
            df = sources[0].get_obs().copy()
        else:
            df = pd.DataFrame(index=[str(i) for i in range(row_counts[0])])
        return df.iloc[order].copy() if order is not None else df

    if not any(s.has_obs for s in sources):
        tot = sum(row_counts)
        idx = np.arange(tot, dtype=np.int64)[order] if order is not None else np.arange(tot, dtype=np.int64)
        return pd.DataFrame(index=[str(int(i)) for i in idx])

    obs_parts = []
    for s, nr in zip(sources, row_counts, strict=True):
        if s.has_obs:
            df_s = s.get_obs().copy()
            for col in df_s.columns:
                if isinstance(df_s[col].dtype, pd.CategoricalDtype):
                    df_s[col] = df_s[col].astype(object)
            obs_parts.append(df_s)
        else:
            obs_parts.append(pd.DataFrame(index=[str(i) for i in range(nr)]))

    out_obs = pd.concat(obs_parts, axis=0, join=join)
    if order is not None:
        out_obs = out_obs.iloc[order].copy()
    return out_obs


# ---------------------------------------------------------------------------
# Column Reindexing Helpers for SSCM Stores & CSR Chunks
# ---------------------------------------------------------------------------


def _prep_sscm_col_projection(
    st_obj: Store,
    src_col_idx: np.ndarray | None,
    col_map: np.ndarray | None,
    G_out: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, bool]:
    """Build `(old_st_for_kept, kept_out_c, keep_col_u8, want_mask, max_dup, all_kept)` for `st_obj` -> `0..G_out-1`."""
    OldG = st_obj.n_cols
    base_c = np.arange(OldG, dtype=np.int64) if src_col_idx is None else src_col_idx
    MidG = len(base_c)
    out_c = np.arange(MidG, dtype=np.int32) if col_map is None else col_map
    if len(out_c) != MidG:
        raise ValueError(f"Column map length {len(out_c)} != source columns {MidG}")

    m = out_c >= 0
    kept_base_c = base_c[m]
    kept_out_c = out_c[m]
    old_st_for_kept = st_obj.stored_of_src[kept_base_c] if OldG > 0 else np.zeros(0, dtype=np.int32)

    keep_col = np.zeros(OldG, dtype=np.uint8)
    if len(old_st_for_kept) > 0:
        keep_col[old_st_for_kept] = 1

    want_mask = 0
    cuts = st_obj.col_cuts
    for s in range(st_obj.grid_cols):
        if np.any(keep_col[cuts[s] : cuts[s + 1]]):
            want_mask |= 1 << s

    if OldG > 0 and len(old_st_for_kept) > 0:
        counts_per_old = np.bincount(old_st_for_kept, minlength=OldG)
        max_dup = int(counts_per_old.max(initial=1))
    else:
        max_dup = 1
    all_kept = len(old_st_for_kept) == OldG and max_dup == 1 and G_out >= OldG
    return old_st_for_kept, kept_out_c, keep_col, want_mask, max_dup, all_kept


def _build_transcode_tables(
    OldG: int,
    old_st_for_kept: np.ndarray,
    kept_out_c: np.ndarray,
    dst_stored_of_src: np.ndarray,
    max_dup: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    new_st_for_kept = dst_stored_of_src[kept_out_c] if len(kept_out_c) > 0 else np.zeros(0, dtype=np.int32)
    new_st_of_old = np.full(OldG, -1, dtype=np.int32)
    if len(old_st_for_kept) > 0:
        new_st_of_old[old_st_for_kept] = new_st_for_kept
    if max_dup <= 1 or OldG == 0:
        return new_st_of_old, None, None

    counts_per_old = np.bincount(old_st_for_kept, minlength=OldG)
    dup_ptr = np.zeros(OldG + 1, dtype=np.int64)
    np.cumsum(counts_per_old, dtype=np.int64, out=dup_ptr[1:])
    order_by_old = np.argsort(old_st_for_kept, kind="mergesort")
    dup_new_st = np.ascontiguousarray(new_st_for_kept[order_by_old], dtype=np.int32)
    return new_st_of_old, dup_ptr, dup_new_st


def _reindex_csr_chunk(csr_in: sp.spmatrix | sp.sparray, col_map: np.ndarray | None, G_out: int) -> sp.csr_array:
    csr = csr_in if (sp.issparse(csr_in) and csr_in.format == "csr") else sp.csr_array(csr_in)
    if col_map is None:
        if int(csr.shape[1]) != G_out:
            raise ValueError(f"CSR chunk has {csr.shape[1]} columns, expected {G_out}")
        return csr if isinstance(csr, sp.csr_array) else sp.csr_array(csr)

    nr, gc = int(csr.shape[0]), int(csr.shape[1])
    if gc != len(col_map):
        raise ValueError(f"CSR chunk has {gc} columns, expected {len(col_map)}")
    if nr == 0 or G_out == 0:
        return sp.csr_array((nr, G_out), dtype=csr.dtype)

    ip = np.asarray(csr.indptr, dtype=np.int64)
    p0, p1 = int(ip[0]), int(ip[nr])
    ip_z = ip[: nr + 1] - p0
    used = p1 - p0
    if used == 0:
        return sp.csr_array((nr, G_out), dtype=csr.dtype)

    idx = csr.indices[p0:p1]
    dat = csr.data[p0:p1]
    mapped = col_map[idx]
    if bool(np.all(col_map >= 0)):
        out = sp.csr_array((dat, mapped, ip_z), shape=(nr, G_out))
        out.indptr = ip_z
        out.indices = mapped
        out.data = dat
        return out

    keep = mapped >= 0
    cs = np.empty(used + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(keep, dtype=np.int64, out=cs[1:])
    new_ip = cs[ip_z]
    new_idx = mapped[keep]
    new_dat = dat[keep]
    out = sp.csr_array((new_dat, new_idx, new_ip), shape=(nr, G_out))
    out.indptr = new_ip
    out.indices = new_idx
    out.data = new_dat
    return out


def _read_sscm_disk_window_store(bm: BackedSSCMMatrix, w0: int, w1: int) -> Store:
    spec = bm._spec
    if bm._row_idx is None:
        sub_rows: slice | np.ndarray = slice(w0, w1)
    else:
        r_sl = bm._row_idx[w0:w1]
        n_sl = len(r_sl)
        if (
            n_sl > 0
            and int(r_sl[-1]) - int(r_sl[0]) == n_sl - 1
            and (n_sl == 1 or bool(np.all(r_sl[1:] - r_sl[:-1] == 1)))
        ):
            sub_rows = slice(int(r_sl[0]), int(r_sl[-1]) + 1)
        else:
            sub_rows = r_sl
    if spec.kind == "sscm_dir":
        assert spec.path is not None
        return _read_sscm_dir_rows(spec.path, sub_rows).store
    if spec.kind == "group":
        return read_rows(spec.group, sub_rows, elem_path="").store
    assert spec.path is not None
    return read_rows(spec.path, sub_rows, elem_path=spec.elem_path).store


# ---------------------------------------------------------------------------
# Unified 2-Pass Streaming, Physical `row_order`, & Exact Out-of-Core Shuffle
# ---------------------------------------------------------------------------


def _stream_encode_to_sink(
    sources: list[_NormalizedSource],
    col_maps: list[np.ndarray | None],
    G_opt: int | None,
    sink: _H5StreamSink | _ZarrStreamSink | _SscmDirStreamSink,
    *,
    chunk_rows: int,
    shuffle: bool,
    seed: int,
    row_order: np.ndarray | Sequence[int] | None = None,
    tile_height: int | None = None,
    validate: bool = False,
    tmp_parent: Path,
    codec_preset: CodecPreset = "balanced",
    final_pipe: TransformPipeline | None = None,
    final_multi: _MultiPipelineState | None = None,
) -> tuple[list[int], int, np.dtype, np.ndarray | None]:
    """Execute Pass 1 (stats + `plan_layout`) and Pass 2 (streaming encode/transcode or bucket gather).

    Returns `(per_source_row_counts, G_out, out_dtype, logical_obs_order_or_None)`.
    """
    nt = get_num_threads()
    step = max(1, int(chunk_rows))

    cnnz_s: np.ndarray | None = np.zeros(G_opt, dtype=np.uint64) if G_opt is not None else None
    csum_s: np.ndarray | None = np.zeros(G_opt, dtype=np.uint64) if G_opt is not None else None
    csumsq_s: np.ndarray | None = np.zeros(G_opt, dtype=np.float64) if G_opt is not None else None

    src_row_counts: list[int] = []
    per_src_chunk_lens: list[list[int]] = []
    rnnz_parts: list[np.ndarray] = []
    rtot_parts: list[np.ndarray] = []
    dtypes_seen: list[np.dtype] = []
    max_val = 0
    exact_row_stats = True

    # ------------------------------------------------------------------
    # PASS 1: Streaming Global Statistics Scan (Zero CSR on SSCM inputs!)
    # ------------------------------------------------------------------
    for s_idx, (src, cmap) in enumerate(zip(sources, col_maps, strict=True)):
        if src.dtype is not None:
            dtypes_seen.append(np.dtype(src.dtype))
        c_lens: list[int] = []

        if src.mode in ("sscm_ram", "sscm_disk"):
            assert G_opt is not None and cnnz_s is not None and csum_s is not None and csumsq_s is not None
            nr_src = int(src.n_rows or 0)
            src_row_counts.append(nr_src)
            if nr_src == 0:
                per_src_chunk_lens.append(c_lens)
                continue

            if src.mode == "sscm_ram":
                st0 = src.store
                assert st0 is not None
                sor0 = st0.stored_of_row
                old_st_k, kept_out_c, keep_col, want_m, max_dup, all_kept = _prep_sscm_col_projection(
                    st0, src.col_idx, cmap, G_opt
                )
                if not all_kept or st0.tile_height > 1:
                    exact_row_stats = False
                for w0 in range(0, nr_src, step):
                    w1 = min(w0 + step, nr_src)
                    wn = w1 - w0
                    c_lens.append(wn)
                    if src.row_idx is None and sor0 is None and w0 == 0 and w1 == st0.n_rows:
                        st_rows_w = None
                    else:
                        log_r = np.arange(w0, w1, dtype=np.int64) if src.row_idx is None else src.row_idx[w0:w1]
                        st_rows_w = np.ascontiguousarray(sor0[log_r] if sor0 is not None else log_r, dtype=np.int64)
                    if want_m != 0 and st0.nnz > 0:
                        cn_st = np.zeros(st0.n_cols, dtype=np.uint64)
                        cs_st = np.zeros(st0.n_cols, dtype=np.uint64)
                        cq_st = np.zeros(st0.n_cols, dtype=np.float64)
                        mv = int(
                            M.scan_store_subset(st0.core, st_rows_w, wn, keep_col, want_m, nt, cn_st, cs_st, cq_st)
                        )
                        if mv > max_val:
                            max_val = mv
                        np.add.at(cnnz_s, kept_out_c, cn_st[old_st_k])
                        np.add.at(csum_s, kept_out_c, cs_st[old_st_k])
                        np.add.at(csumsq_s, kept_out_c, cq_st[old_st_k])

                    if not st0._has_cached_row_nnz:
                        th_sh = st0.tile_height_shift
                        p_idx = slice(None) if st_rows_w is None else (st_rows_w >> th_sh)
                        pnnz = st0.grid_row_nnz[p_idx]
                        ptot = st0.grid_row_sum[p_idx]
                        if st_rows_w is None:
                            pnnz = np.repeat(pnnz, st0.tile_height)[:wn]
                            ptot = np.repeat(ptot, st0.tile_height)[:wn]
                        ub_rn = np.minimum(G_opt, pnnz.astype(np.uint64) * max_dup).astype(np.uint32)
                        ub_rt = ub_rn.astype(np.uint64) + (ptot - pnnz.astype(np.uint64)) * max_dup
                        rnnz_parts.append(ub_rn)
                        rtot_parts.append(ub_rt)
                    else:
                        sr_nnz = st0.row_nnz_stored if st_rows_w is None else st0.row_nnz_stored[st_rows_w]
                        sr_tot = st0.row_sum_stored if st_rows_w is None else st0.row_sum_stored[st_rows_w]
                        if all_kept:
                            rnnz_parts.append(np.ascontiguousarray(sr_nnz, dtype=np.uint32))
                            rtot_parts.append(np.ascontiguousarray(sr_tot, dtype=np.uint64))
                        else:
                            ub_rn = np.minimum(G_opt, sr_nnz.astype(np.uint64) * max_dup).astype(np.uint32)
                            ub_rt = ub_rn.astype(np.uint64) + (sr_tot - sr_nnz.astype(np.uint64)) * max_dup
                            rnnz_parts.append(ub_rn)
                            rtot_parts.append(ub_rt)
            else:
                bm = src.backed_mat
                assert bm is not None
                for w0 in range(0, nr_src, step):
                    w1 = min(w0 + step, nr_src)
                    wn = w1 - w0
                    c_lens.append(wn)
                    win_st = _read_sscm_disk_window_store(bm, w0, w1)
                    old_st_k, kept_out_c, keep_col, want_m, max_dup, all_kept = _prep_sscm_col_projection(
                        win_st, src.col_idx, cmap, G_opt
                    )
                    if not all_kept or win_st.tile_height > 1:
                        exact_row_stats = False
                    if want_m != 0 and win_st.nnz > 0:
                        cn_st = np.zeros(win_st.n_cols, dtype=np.uint64)
                        cs_st = np.zeros(win_st.n_cols, dtype=np.uint64)
                        cq_st = np.zeros(win_st.n_cols, dtype=np.float64)
                        mv = int(
                            M.scan_store_subset(win_st.core, None, wn, keep_col, want_m, nt, cn_st, cs_st, cq_st)
                        )
                        if mv > max_val:
                            max_val = mv
                        np.add.at(cnnz_s, kept_out_c, cn_st[old_st_k])
                        np.add.at(csum_s, kept_out_c, cs_st[old_st_k])
                        np.add.at(csumsq_s, kept_out_c, cq_st[old_st_k])

                    sr_nnz = win_st.row_nnz
                    sr_tot = win_st.row_sum
                    if all_kept:
                        rnnz_parts.append(np.ascontiguousarray(sr_nnz, dtype=np.uint32))
                        rtot_parts.append(np.ascontiguousarray(sr_tot, dtype=np.uint64))
                    else:
                        ub_rn = np.minimum(G_opt, sr_nnz.astype(np.uint64) * max_dup).astype(np.uint32)
                        ub_rt = ub_rn.astype(np.uint64) + (sr_tot - sr_nnz.astype(np.uint64)) * max_dup
                        rnnz_parts.append(ub_rn)
                        rtot_parts.append(ub_rt)
                    del win_st
            per_src_chunk_lens.append(c_lens)

        else:
            assert src.csr_iter_fn is not None
            seen_r = 0
            for raw_c in src.csr_iter_fn(step):
                if src.dtype is None and not dtypes_seen:
                    dtypes_seen.append(np.dtype(raw_c.dtype) if hasattr(raw_c, "dtype") else np.dtype("float32"))
                csr_raw = raw_c if (sp.issparse(raw_c) and raw_c.format == "csr") else sp.csr_array(raw_c)
                raw_c = None
                if csr_raw.ndim != 2:
                    raise ValueError(f"Source {s_idx} chunk must be 2D, got {csr_raw.ndim}D")
                if G_opt is None:
                    G_opt = int(csr_raw.shape[1]) if cmap is None else int(np.max(cmap) + 1 if len(cmap) else 0)
                    cnnz_s = np.zeros(G_opt, dtype=np.uint64)
                    csum_s = np.zeros(G_opt, dtype=np.uint64)
                    csumsq_s = np.zeros(G_opt, dtype=np.float64)
                csr_c = _reindex_csr_chunk(csr_raw, cmap, G_opt)
                del csr_raw
                nr_c, _, ip, ip_i64, idx, idx_i64, dat, dkind = _prep_csr_buffers(csr_c)
                del csr_c
                c_lens.append(nr_c)
                seen_r += nr_c
                if nr_c > 0:
                    assert cnnz_s is not None and csum_s is not None and csumsq_s is not None
                    rn_c = np.zeros(nr_c, dtype=np.uint32)
                    rt_c = np.zeros(nr_c, dtype=np.uint64)
                    try:
                        mv = int(
                            M.scan_csr_chunk(
                                nr_c, G_opt, ip, ip_i64, idx, idx_i64, dat, dkind, nt, rn_c, rt_c, cnnz_s, csum_s, csumsq_s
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
                    rnnz_parts.append(rn_c)
                    rtot_parts.append(rt_c)
                ip = idx = dat = None
            src_row_counts.append(seen_r)
            per_src_chunk_lens.append(c_lens)

    if G_opt is None:
        raise ValueError("Cannot infer n_cols from empty chunk iterable")
    if cnnz_s is None:
        cnnz_s = np.zeros(G_opt, dtype=np.uint64)
        csum_s = np.zeros(G_opt, dtype=np.uint64)
        csumsq_s = np.zeros(G_opt, dtype=np.float64)
    assert csum_s is not None and csumsq_s is not None

    G_out = int(G_opt)
    N_tot = sum(src_row_counts)
    raw_dt = np.result_type(*dtypes_seen) if dtypes_seen else np.dtype("float32")
    out_dt = np.dtype("float32") if raw_dt == np.dtype("float16") else np.dtype(raw_dt)

    ro_validated = _validate_row_order(row_order, N_tot)
    phys_order: np.ndarray | None = None
    obs_order: np.ndarray | None = None
    if shuffle:
        rng = np.random.default_rng(seed)
        phys_order = rng.permutation(N_tot).astype(np.int64, copy=False)
        obs_order = phys_order
    elif ro_validated is not None:
        phys_order = ro_validated
        obs_order = None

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

    exact_nnz_sum = int(cnnz_s.sum(dtype=np.uint64))
    raw_nnz_sum = int(rnnz_all.sum(dtype=np.uint64)) if exact_row_stats else exact_nnz_sum
    n_ne = int(np.count_nonzero(rnnz_all))
    max_row_nnz = int(rnnz_all.max(initial=0))
    max_row_exc = int((rtot_all - rnnz_all.astype(np.uint64)).max(initial=0))
    w_rnnz = (
        float(np.dot(rnnz_all.astype(np.float64), rnnz_all.astype(np.float64))) / float(raw_nnz_sum)
        if (exact_row_stats and raw_nnz_sum > 0 and phys_order is None)
        else None
    )
    eff_th = resolve_tile_height(N_tot, G_out, exact_nnz_sum, tile_height, nnz_weighted_row_nnz=w_rnnz)
    n_ne_gr, max_gr_nnz, max_gr_exc = _grid_row_stats_from_row_arrays(rnnz_all, rtot_all, eff_th, phys_order)
    del rnnz_all, rtot_all

    dst_lay = plan_layout(
        cnnz_s.astype(np.int64),
        csum_s.astype(np.float64),
        N_tot,
        col_sumsq=csumsq_s,
        codec_preset=codec_preset,
        tile_height=eff_th,
        n_nonempty_rows=n_ne,
        n_nonempty_grid_rows=n_ne_gr,
        max_row_nnz=max_row_nnz,
        max_grid_row_nnz=max_gr_nnz,
        max_value=max_val,
        max_row_excess=max_row_exc,
        max_grid_row_excess=max_gr_exc,
        col_nnz_exact=True,
        has_row_order=(ro_validated is not None),
    )
    del csum_s, csumsq_s

    Np = dst_lay.grid_rows
    rlen_all = np.zeros(Np, dtype=np.uint32)
    rnnz_out = np.zeros(Np, dtype=np.uint32)
    rtot_st = np.zeros(Np, dtype=np.uint64)
    fb = M.FrameBuilder(0, True)
    dst_lt = dst_lay.c_tuple()

    if N_tot == 0 or G_out == 0 or exact_nnz_sum == 0:
        hdr64 = fb.finish(dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_tot, 0)
        cnnz_st0 = np.zeros(G_out, dtype=np.uint64)
        prov0 = build_provenance_bytes(
            origin="stream_write",
            planner="nb_dp_v1",
            preset=codec_preset,
            lay=dst_lay,
            tile_height_req=tile_height,
            enc_stats={
                "n_bitmap64": 0,
                "n_sef64": 0,
                "n_absef64": 0,
                "n_all_ones": 0,
                "n_ovf_mode0": 0,
                "n_ovf_mode1": 0,
            },
        )
        aux_b = M.build_aux(
            dst_lt,
            dst_lay.src_of_stored,
            dst_lay.stored_of_src,
            N_tot,
            0,
            rlen_all,
            rnnz_out,
            rtot_st,
            cnnz_st0,
            ro_validated,
            prov0,
        )
        eff_dt0 = final_pipe.dtype if final_pipe is not None else out_dt
        eff_p0 = final_pipe._materialize_quantization(max_value=0) if final_pipe is not None else None
        eff_m0 = (
            _MultiPipelineState(
                tuple(p._materialize_quantization(max_value=0) for p in final_multi.pipes),
                final_multi.pipe_of_row,
                final_multi.local_row,
                final_multi.formula_store_rows,
                final_multi.formula_out_rows,
            )
            if final_multi is not None
            else None
        )
        sink.finalize(hdr64, aux_b, shape=(N_tot, G_out), out_dt=eff_dt0, pipe=eff_p0, multi=eff_m0)
        return src_row_counts, G_out, eff_dt0, obs_order

    # ------------------------------------------------------------------
    # PASS 2A (Sequential): Direct Compressed Transcode + CSR Streaming
    # ------------------------------------------------------------------
    stream_stats_acc: dict[str, int] | None = {
        "n_bitmap64": 0,
        "n_sef64": 0,
        "n_absef64": 0,
        "n_all_ones": 0,
        "n_ovf_mode0": 0,
        "n_ovf_mode1": 0,
    }
    if phys_order is None:
        B = dst_lay.tile_height
        step_b = max(B, (step // B) * B) if B > 1 else step
        cur_phys = 0
        carry_csr: sp.csr_array | None = None

        def _emit_payload(
            pay_obj: Any,
            nr_s: int,
            nr_gr: int,
            rnnz_sub: np.ndarray,
            rtot_sub: np.ndarray,
            rlen_sub: np.ndarray,
        ) -> None:
            nonlocal cur_phys
            pay_mv = memoryview(pay_obj).cast("B")
            pay_len = len(pay_mv)
            sub_nnz = int(rnnz_sub.sum(dtype=np.uint64))
            est_tot = (
                int(pay_len * (exact_nnz_sum / sub_nnz) * 1.06) + 4096
                if (exact_nnz_sum > 0 and sub_nnz > 0)
                else int(pay_len * (max(Np, 1) / max(nr_gr, 1)) * 1.06) + 4096
            )
            if validate and pay_len > 0 and sub_nnz > 0:
                val_lay = Layout(
                    n_rows=nr_s,
                    n_cols=G_out,
                    col_cuts=dst_lay.col_cuts,
                    src_of_stored=dst_lay.src_of_stored,
                    stored_of_src=dst_lay.stored_of_src,
                    max_value=min(0xFFFFFFFF, max(dst_lay.max_value, int(rtot_sub.max(initial=0)))),
                    wm=dst_lay.wm,
                    wl=dst_lay.wl,
                    col_nnz_exact=False,
                    has_row_order=False,
                    tile_height=B,
                )
                val_lt = val_lay.c_tuple()
                v_cnnz = np.minimum(cnnz_s[dst_lay.src_of_stored], np.uint64(nr_s))
                v_fd = M.frame_data_chunks(val_lt, val_lay.src_of_stored, val_lay.stored_of_src, nr_s, sub_nnz, (pay_mv,))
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
            fb.append(pay_mv)
            sink.write(pay_mv, max(pay_len, est_tot))
            cur_phys += nr_gr

        def _encode_csr_sub(sub_csr: sp.spmatrix | sp.sparray) -> None:
            nr_s, _, ip_s, ip64_s, idx_s, idx64_s, dat_s, dk_s = _prep_csr_buffers(sub_csr)
            del sub_csr
            nr_gr = ((nr_s - 1) >> dst_lay.tile_height_shift) + 1
            rlen_sub = rlen_all[cur_phys : cur_phys + nr_gr]
            rnnz_sub = rnnz_out[cur_phys : cur_phys + nr_gr]
            rtot_sub = rtot_st[cur_phys : cur_phys + nr_gr]
            if stream_stats_acc is not None:
                pay, st_p = M.encode_csr_payload(
                    dst_lt,
                    dst_lay.src_of_stored,
                    dst_lay.stored_of_src,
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
                for k_st in stream_stats_acc:
                    stream_stats_acc[k_st] += int(st_p[k_st])
            else:
                pay = M.encode_csr_payload(
                    dst_lt,
                    dst_lay.src_of_stored,
                    dst_lay.stored_of_src,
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
                    False,
                )
            del ip_s, idx_s, dat_s
            _emit_payload(pay, nr_s, nr_gr, rnnz_sub, rtot_sub, rlen_sub)

        def _push_csr_with_carry(csr_c: sp.csr_array) -> None:
            nonlocal carry_csr
            if int(csr_c.shape[0]) == 0:
                return
            if B == 1 or (carry_csr is None and (int(csr_c.shape[0]) % B) == 0):
                _encode_csr_sub(csr_c)
                return
            comb = sp.vstack([carry_csr, csr_c], format="csr") if carry_csr is not None else csr_c
            carry_csr = None
            n_c = int(comb.shape[0])
            full_n = (n_c // B) * B
            if full_n > 0:
                _encode_csr_sub(comb if full_n == n_c else comb[:full_n])
            if n_c > full_n:
                tail = comb[full_n:]
                carry_csr = sp.csr_array((tail.data.copy(), tail.indices.copy(), tail.indptr.copy()), shape=tail.shape)

        def _sscm_rows_to_aligned_csr(
            st_obj: Store, r_sel: np.ndarray | None, col_idx: np.ndarray | None, cmap: np.ndarray | None
        ) -> sp.csr_array:
            m_tmp = SSCMMatrix._from_parts(
                st_obj, TransformPipeline(dtype=np.dtype("uint32")), row_idx=r_sel, col_idx=col_idx
            )
            return _reindex_csr_chunk(m_tmp.tocsr(), cmap, G_out)

        for s_idx, (src, cmap, exp_chunks) in enumerate(zip(sources, col_maps, per_src_chunk_lens, strict=True)):
            if src.mode in ("sscm_ram", "sscm_disk"):
                nr_src = src_row_counts[s_idx]
                if nr_src == 0:
                    continue
                pos_r = 0
                if carry_csr is not None and int(carry_csr.shape[0]) > 0:
                    need_head = min(B - int(carry_csr.shape[0]), nr_src)
                    if src.mode == "sscm_ram":
                        assert src.store is not None
                        r_sub = np.arange(0, need_head, dtype=np.int64) if src.row_idx is None else src.row_idx[:need_head]
                        head_csr = _sscm_rows_to_aligned_csr(src.store, r_sub, src.col_idx, cmap)
                    else:
                        assert src.backed_mat is not None
                        win_h = _read_sscm_disk_window_store(src.backed_mat, 0, need_head)
                        head_csr = _sscm_rows_to_aligned_csr(win_h, None, src.col_idx, cmap)
                    _push_csr_with_carry(head_csr)
                    pos_r += need_head
                    if pos_r >= nr_src:
                        continue

                # Transcode aligned grid-row windows directly in the compressed SSCM domain!
                rem_total = nr_src - pos_r
                is_last_nonempty_src = all(c == 0 for c in src_row_counts[s_idx + 1 :])
                transcode_end = nr_src if (B == 1 or is_last_nonempty_src) else (pos_r + (rem_total // B) * B)

                if src.mode == "sscm_ram":
                    st0 = src.store
                    assert st0 is not None
                    sor0 = st0.stored_of_row
                    old_st_k, kept_out_c, _, want_m, max_dup, _ = _prep_sscm_col_projection(
                        st0, src.col_idx, cmap, G_out
                    )
                    new_st_of_old, dup_ptr, dup_new_st = _build_transcode_tables(
                        st0.n_cols, old_st_k, kept_out_c, dst_lay.stored_of_src, max_dup
                    )
                    while pos_r < transcode_end:
                        w1 = min(pos_r + step_b, transcode_end)
                        wn = w1 - pos_r
                        nr_gr = ((wn - 1) >> dst_lay.tile_height_shift) + 1
                        rlen_sub = rlen_all[cur_phys : cur_phys + nr_gr]
                        rnnz_sub = rnnz_out[cur_phys : cur_phys + nr_gr]
                        rtot_sub = rtot_st[cur_phys : cur_phys + nr_gr]
                        if want_m == 0 or st0.nnz == 0:
                            cur_phys += nr_gr
                        else:
                            if src.row_idx is None and sor0 is None and pos_r == 0 and w1 == st0.n_rows:
                                st_rows_w = None
                            else:
                                log_r = (
                                    np.arange(pos_r, w1, dtype=np.int64)
                                    if src.row_idx is None
                                    else src.row_idx[pos_r:w1]
                                )
                                st_rows_w = np.ascontiguousarray(
                                    sor0[log_r] if sor0 is not None else log_r, dtype=np.int64
                                )
                            stream_stats_acc = None
                            fr = M.transcode_rows(
                                st0.core,
                                dst_lt,
                                dst_lay.src_of_stored,
                                dst_lay.stored_of_src,
                                st_rows_w,
                                wn,
                                new_st_of_old,
                                dup_ptr,
                                dup_new_st,
                                want_m,
                                nt,
                                rlen_sub,
                                rnnz_sub,
                                rtot_sub,
                            )
                            _emit_payload(memoryview(fr)[HEADER_BYTES:], wn, nr_gr, rnnz_sub, rtot_sub, rlen_sub)
                            del fr
                        pos_r = w1

                    if pos_r < nr_src:
                        r_tail = np.arange(pos_r, nr_src, dtype=np.int64) if src.row_idx is None else src.row_idx[pos_r:nr_src]
                        _push_csr_with_carry(_sscm_rows_to_aligned_csr(st0, r_tail, src.col_idx, cmap))
                else:
                    bm = src.backed_mat
                    assert bm is not None
                    while pos_r < transcode_end:
                        w1 = min(pos_r + step_b, transcode_end)
                        wn = w1 - pos_r
                        nr_gr = ((wn - 1) >> dst_lay.tile_height_shift) + 1
                        rlen_sub = rlen_all[cur_phys : cur_phys + nr_gr]
                        rnnz_sub = rnnz_out[cur_phys : cur_phys + nr_gr]
                        rtot_sub = rtot_st[cur_phys : cur_phys + nr_gr]
                        win_st = _read_sscm_disk_window_store(bm, pos_r, w1)
                        old_st_k, kept_out_c, _, want_m, max_dup, _ = _prep_sscm_col_projection(
                            win_st, src.col_idx, cmap, G_out
                        )
                        if want_m == 0 or win_st.nnz == 0:
                            cur_phys += nr_gr
                        else:
                            new_st_of_old, dup_ptr, dup_new_st = _build_transcode_tables(
                                win_st.n_cols, old_st_k, kept_out_c, dst_lay.stored_of_src, max_dup
                            )
                            stream_stats_acc = None
                            fr = M.transcode_rows(
                                win_st.core,
                                dst_lt,
                                dst_lay.src_of_stored,
                                dst_lay.stored_of_src,
                                None,
                                wn,
                                new_st_of_old,
                                dup_ptr,
                                dup_new_st,
                                want_m,
                                nt,
                                rlen_sub,
                                rnnz_sub,
                                rtot_sub,
                            )
                            _emit_payload(memoryview(fr)[HEADER_BYTES:], wn, nr_gr, rnnz_sub, rtot_sub, rlen_sub)
                            del fr
                        del win_st
                        pos_r = w1

                    if pos_r < nr_src:
                        win_t = _read_sscm_disk_window_store(bm, pos_r, nr_src)
                        _push_csr_with_carry(_sscm_rows_to_aligned_csr(win_t, None, src.col_idx, cmap))
                        del win_t
            else:
                assert src.csr_iter_fn is not None
                seen_c = 0
                for raw_c in src.csr_iter_fn(step):
                    if seen_c >= len(exp_chunks):
                        raise ValueError(
                            f"Non-deterministic chunks iterable on source {s_idx}: Pass 2 yielded extra chunks"
                        )
                    csr_c = _reindex_csr_chunk(raw_c, cmap, G_out)
                    raw_c = None
                    if int(csr_c.shape[0]) != exp_chunks[seen_c]:
                        raise ValueError(
                            f"Non-deterministic chunk row count at chunk {seen_c}: {csr_c.shape[0]} != {exp_chunks[seen_c]}"
                        )
                    seen_c += 1
                    _push_csr_with_carry(csr_c)
                    del csr_c
                if seen_c != len(exp_chunks):
                    raise ValueError(
                        f"Non-deterministic chunks iterable on source {s_idx}: yielded {seen_c} chunks, expected {len(exp_chunks)}"
                    )

        if carry_csr is not None and int(carry_csr.shape[0]) > 0:
            _encode_csr_sub(carry_csr)
            carry_csr = None

    # ------------------------------------------------------------------
    # PASS 2B (`shuffle=True` or `row_order is not None`): Bucket Gather
    # ------------------------------------------------------------------
    else:
        stream_stats_acc = None
        dst_of_src = np.empty(N_tot, dtype=np.int64)
        dst_of_src[phys_order] = np.arange(N_tot, dtype=np.int64)

        B = dst_lay.tile_height
        row_lay = Layout(
            n_rows=N_tot,
            n_cols=G_out,
            col_cuts=dst_lay.col_cuts,
            src_of_stored=dst_lay.src_of_stored,
            stored_of_src=dst_lay.stored_of_src,
            max_value=dst_lay.max_value,
            wm=dst_lay.wm,
            wl=dst_lay.wl,
            col_nnz_exact=False,
            has_row_order=False,
            tile_height=1,
        )
        row_lt = row_lay.c_tuple()

        if N_tot <= step:
            bucket_rows = max(B, ((N_tot + B - 1) // B) * B)
        else:
            est_total_b = max(N_tot * 8, int(exact_nnz_sum * 2.5))
            rows_64mb = max(step, int(N_tot * (64 << 20) // max(est_total_b, 1)))
            raw_b_rows = min(rows_64mb, max(step, (N_tot + 127) // 128))
            bucket_rows = max(B, ((raw_b_rows + B - 1) // B) * B)
            if bucket_rows >= N_tot:
                bucket_rows = max(B, (((N_tot + 1) // 2 + B - 1) // B) * B)

        n_buckets = (N_tot + bucket_rows - 1) // bucket_rows
        in_ram_single_bucket = n_buckets <= 1

        meta_dt = np.dtype([("slot", "<i8"), ("rlen", "<u4"), ("rnnz", "<u4"), ("rtot", "<u8")])
        shuf_dir: Path | None = None
        ram_pay_parts: list[bytes] = []
        ram_meta_parts: list[np.ndarray] = []

        if not in_ram_single_bucket:
            shuf_dir = tmp_parent / f".sscm_shuf_{os.getpid()}_{uuid.uuid4().hex[:10]}"
            shuf_dir.mkdir(parents=True, exist_ok=False)

        try:
            src_cursor = 0

            def _scatter_encoded_chunk(
                pay_mv: memoryview, rlen_c: np.ndarray, rnnz_c: np.ndarray, rtot_c: np.ndarray
            ) -> None:
                nonlocal src_cursor
                nr_c = len(rlen_c)
                if nr_c == 0:
                    return
                dst_idx = dst_of_src[src_cursor : src_cursor + nr_c]
                src_cursor += nr_c

                if in_ram_single_bucket:
                    if len(pay_mv) > 0:
                        ram_pay_parts.append(bytes(pay_mv))
                    meta_c = np.empty(nr_c, dtype=meta_dt)
                    meta_c["slot"] = dst_idx
                    meta_c["rlen"] = rlen_c
                    meta_c["rnnz"] = rnnz_c
                    meta_c["rtot"] = rtot_c
                    ram_meta_parts.append(meta_c)
                    return

                assert shuf_dir is not None
                b_ids = dst_idx // bucket_rows
                slots = dst_idx % bucket_rows
                s_ord = np.argsort(b_ids, kind="mergesort").astype(np.int64, copy=False)
                b_sorted = b_ids[s_ord]
                rlen_sorted = rlen_c[s_ord]

                src_off_c = np.empty(nr_c + 1, dtype=np.uint64)
                src_off_c[0] = 0
                np.cumsum(rlen_c, dtype=np.uint64, out=src_off_c[1:])

                dst_off_c = np.empty(nr_c + 1, dtype=np.uint64)
                dst_off_c[0] = 0
                np.cumsum(rlen_sorted, dtype=np.uint64, out=dst_off_c[1:])

                chunk_nnz = int(rnnz_c.sum(dtype=np.uint64))
                if chunk_nnz > 0 and int(dst_off_c[-1]) > 0:
                    c_lay = Layout(
                        n_rows=nr_c,
                        n_cols=G_out,
                        col_cuts=row_lay.col_cuts,
                        src_of_stored=row_lay.src_of_stored,
                        stored_of_src=row_lay.stored_of_src,
                        max_value=row_lay.max_value,
                        wm=row_lay.wm,
                        wl=row_lay.wl,
                        col_nnz_exact=False,
                        has_row_order=False,
                        tile_height=1,
                    )
                    gathered_fr = M.shuffle_frame_rows(
                        c_lay.c_tuple(),
                        c_lay.src_of_stored,
                        c_lay.stored_of_src,
                        chunk_nnz,
                        pay_mv,
                        src_off_c,
                        s_ord,
                        dst_off_c,
                        nt,
                    )
                    g_mv = memoryview(gathered_fr)[HEADER_BYTES:]
                else:
                    gathered_fr = None
                    g_mv = memoryview(b"")

                meta_sorted = np.empty(nr_c, dtype=meta_dt)
                meta_sorted["slot"] = slots[s_ord]
                meta_sorted["rlen"] = rlen_sorted
                meta_sorted["rnnz"] = rnnz_c[s_ord]
                meta_sorted["rtot"] = rtot_c[s_ord]

                u_b, b_starts, b_counts = np.unique(b_sorted, return_index=True, return_counts=True)
                for bi, st_i, cnt_i in zip(u_b, b_starts, b_counts, strict=True):
                    lo_i = int(st_i)
                    hi_i = lo_i + int(cnt_i)
                    b_int = int(bi)
                    blo = int(dst_off_c[lo_i])
                    bhi = int(dst_off_c[hi_i])
                    if bhi > blo:
                        with open(shuf_dir / f"b_{b_int}.dat", "ab") as f_dat:
                            _write_exact_to_handle(f_dat, g_mv[blo:bhi])
                    with open(shuf_dir / f"b_{b_int}.meta", "ab") as f_meta:
                        _write_exact_to_handle(f_meta, memoryview(meta_sorted[lo_i:hi_i]).cast("B"))
                del gathered_fr

            for s_idx, (src, cmap, exp_chunks) in enumerate(zip(sources, col_maps, per_src_chunk_lens, strict=True)):
                if src.mode in ("sscm_ram", "sscm_disk"):
                    nr_src = src_row_counts[s_idx]
                    if nr_src == 0:
                        continue
                    if src.mode == "sscm_ram":
                        st0 = src.store
                        assert st0 is not None
                        sor0 = st0.stored_of_row
                        old_st_k, kept_out_c, _, want_m, max_dup, _ = _prep_sscm_col_projection(
                            st0, src.col_idx, cmap, G_out
                        )
                        new_st_of_old, dup_ptr, dup_new_st = _build_transcode_tables(
                            st0.n_cols, old_st_k, kept_out_c, row_lay.stored_of_src, max_dup
                        )
                        for w0 in range(0, nr_src, step):
                            w1 = min(w0 + step, nr_src)
                            wn = w1 - w0
                            rlen_c = np.zeros(wn, dtype=np.uint32)
                            rnnz_c = np.zeros(wn, dtype=np.uint32)
                            rtot_c = np.zeros(wn, dtype=np.uint64)
                            if want_m == 0 or st0.nnz == 0:
                                _scatter_encoded_chunk(memoryview(b""), rlen_c, rnnz_c, rtot_c)
                            else:
                                log_r = (
                                    np.arange(w0, w1, dtype=np.int64)
                                    if src.row_idx is None
                                    else src.row_idx[w0:w1]
                                )
                                st_rows_w = (
                                    None
                                    if (src.row_idx is None and sor0 is None and w0 == 0 and w1 == st0.n_rows)
                                    else np.ascontiguousarray(sor0[log_r] if sor0 is not None else log_r, dtype=np.int64)
                                )
                                fr = M.transcode_rows(
                                    st0.core,
                                    row_lt,
                                    row_lay.src_of_stored,
                                    row_lay.stored_of_src,
                                    st_rows_w,
                                    wn,
                                    new_st_of_old,
                                    dup_ptr,
                                    dup_new_st,
                                    want_m,
                                    nt,
                                    rlen_c,
                                    rnnz_c,
                                    rtot_c,
                                )
                                _scatter_encoded_chunk(memoryview(fr)[HEADER_BYTES:], rlen_c, rnnz_c, rtot_c)
                                del fr
                    else:
                        bm = src.backed_mat
                        assert bm is not None
                        for w0 in range(0, nr_src, step):
                            w1 = min(w0 + step, nr_src)
                            wn = w1 - w0
                            rlen_c = np.zeros(wn, dtype=np.uint32)
                            rnnz_c = np.zeros(wn, dtype=np.uint32)
                            rtot_c = np.zeros(wn, dtype=np.uint64)
                            win_st = _read_sscm_disk_window_store(bm, w0, w1)
                            old_st_k, kept_out_c, _, want_m, max_dup, _ = _prep_sscm_col_projection(
                                win_st, src.col_idx, cmap, G_out
                            )
                            if want_m == 0 or win_st.nnz == 0:
                                _scatter_encoded_chunk(memoryview(b""), rlen_c, rnnz_c, rtot_c)
                            else:
                                new_st_of_old, dup_ptr, dup_new_st = _build_transcode_tables(
                                    win_st.n_cols, old_st_k, kept_out_c, row_lay.stored_of_src, max_dup
                                )
                                fr = M.transcode_rows(
                                    win_st.core,
                                    row_lt,
                                    row_lay.src_of_stored,
                                    row_lay.stored_of_src,
                                    None,
                                    wn,
                                    new_st_of_old,
                                    dup_ptr,
                                    dup_new_st,
                                    want_m,
                                    nt,
                                    rlen_c,
                                    rnnz_c,
                                    rtot_c,
                                )
                                _scatter_encoded_chunk(memoryview(fr)[HEADER_BYTES:], rlen_c, rnnz_c, rtot_c)
                                del fr
                            del win_st
                else:
                    assert src.csr_iter_fn is not None
                    seen_c = 0
                    for raw_c in src.csr_iter_fn(step):
                        if seen_c >= len(exp_chunks):
                            raise ValueError("Non-deterministic chunks iterable during bucket Pass 2")
                        csr_c = _reindex_csr_chunk(raw_c, cmap, G_out)
                        raw_c = None
                        nr_c, _, ip_s, ip64_s, idx_s, idx64_s, dat_s, dk_s = _prep_csr_buffers(csr_c)
                        del csr_c
                        if nr_c != exp_chunks[seen_c]:
                            raise ValueError("Non-deterministic chunk row count during bucket Pass 2")
                        seen_c += 1
                        if nr_c > 0:
                            rlen_c = np.zeros(nr_c, dtype=np.uint32)
                            rnnz_c = np.zeros(nr_c, dtype=np.uint32)
                            rtot_c = np.zeros(nr_c, dtype=np.uint64)
                            pay = M.encode_csr_payload(
                                row_lt,
                                row_lay.src_of_stored,
                                row_lay.stored_of_src,
                                nr_c,
                                ip_s,
                                ip64_s,
                                idx_s,
                                idx64_s,
                                dat_s,
                                dk_s,
                                None,
                                nt,
                                rlen_c,
                                rnnz_c,
                                rtot_c,
                                False,
                            )
                            _scatter_encoded_chunk(memoryview(pay), rlen_c, rnnz_c, rtot_c)
                            del pay
                        del ip_s, idx_s, dat_s

            cur_phys = 0
            id_new_st = np.arange(G_out, dtype=np.int32)
            want_all = (1 << dst_lay.grid_cols) - 1 if dst_lay.grid_cols < 64 else ((1 << 64) - 1)

            for b_idx in range(n_buckets):
                b_lo_row = b_idx * bucket_rows
                M_b = min(bucket_rows, N_tot - b_lo_row)
                nr_gr_b = ((M_b - 1) >> dst_lay.tile_height_shift) + 1

                if in_ram_single_bucket:
                    b_meta = ram_meta_parts[0] if len(ram_meta_parts) == 1 else np.concatenate(ram_meta_parts)
                    b_raw = b"".join(ram_pay_parts)
                    ram_meta_parts.clear()
                    ram_pay_parts.clear()
                else:
                    assert shuf_dir is not None
                    meta_p = shuf_dir / f"b_{b_idx}.meta"
                    dat_p = shuf_dir / f"b_{b_idx}.dat"
                    b_meta = np.frombuffer(meta_p.read_bytes(), dtype=meta_dt)
                    meta_p.unlink()
                    if dat_p.exists():
                        b_raw = dat_p.read_bytes()
                        dat_p.unlink()
                    else:
                        b_raw = b""

                inv_slot = np.empty(M_b, dtype=np.int64)
                inv_slot[b_meta["slot"]] = np.arange(M_b, dtype=np.int64)

                rlen_in = b_meta["rlen"]
                ord_rlen = np.ascontiguousarray(rlen_in[inv_slot], dtype=np.uint32)
                ord_rnnz = np.ascontiguousarray(b_meta["rnnz"][inv_slot], dtype=np.uint32)
                ord_rtot = np.ascontiguousarray(b_meta["rtot"][inv_slot], dtype=np.uint64)
                b_nnz = int(ord_rnnz.sum(dtype=np.uint64))

                if b_nnz == 0 or len(b_raw) == 0:
                    del b_raw, b_meta
                    cur_phys += nr_gr_b
                    continue

                src_off_b = np.empty(M_b + 1, dtype=np.uint64)
                src_off_b[0] = 0
                np.cumsum(rlen_in, dtype=np.uint64, out=src_off_b[1:])

                dst_off_b = np.empty(M_b + 1, dtype=np.uint64)
                dst_off_b[0] = 0
                np.cumsum(ord_rlen, dtype=np.uint64, out=dst_off_b[1:])

                b_lay = Layout(
                    n_rows=M_b,
                    n_cols=G_out,
                    col_cuts=row_lay.col_cuts,
                    src_of_stored=row_lay.src_of_stored,
                    stored_of_src=row_lay.stored_of_src,
                    max_value=row_lay.max_value,
                    wm=row_lay.wm,
                    wl=row_lay.wl,
                    col_nnz_exact=False,
                    has_row_order=False,
                    tile_height=1,
                )
                b_lt = b_lay.c_tuple()
                framed_b = M.shuffle_frame_rows(
                    b_lt,
                    b_lay.src_of_stored,
                    b_lay.stored_of_src,
                    b_nnz,
                    b_raw,
                    src_off_b,
                    inv_slot,
                    dst_off_b,
                    nt,
                )
                del b_raw, b_meta

                rlen_sub = rlen_all[cur_phys : cur_phys + nr_gr_b]
                rnnz_sub = rnnz_out[cur_phys : cur_phys + nr_gr_b]
                rtot_sub = rtot_st[cur_phys : cur_phys + nr_gr_b]

                if B == 1:
                    rlen_sub[:] = ord_rlen
                    rnnz_sub[:] = ord_rnnz
                    rtot_sub[:] = ord_rtot
                    pay_b = memoryview(framed_b)[HEADER_BYTES:]
                    est_tot = int(len(pay_b) * (N_tot / max(M_b, 1)) * 1.06) + 4096
                    fb.append(pay_b)
                    sink.write(pay_b, max(len(pay_b), est_tot))
                    del framed_b
                else:
                    b_cnnz = np.minimum(cnnz_s[row_lay.src_of_stored], np.uint64(M_b))
                    aux_b_tmp = M.build_aux(
                        b_lt, b_lay.src_of_stored, b_lay.stored_of_src, M_b, b_nnz, ord_rlen, ord_rnnz, ord_rtot, b_cnnz, None
                    )
                    st_b_tmp = Store(framed_b, aux_b_tmp, verify_checksum=False)
                    del framed_b, aux_b_tmp
                    fr_tr = M.transcode_rows(
                        st_b_tmp.core,
                        dst_lt,
                        dst_lay.src_of_stored,
                        dst_lay.stored_of_src,
                        None,
                        M_b,
                        id_new_st,
                        None,
                        None,
                        want_all,
                        nt,
                        rlen_sub,
                        rnnz_sub,
                        rtot_sub,
                    )
                    del st_b_tmp
                    pay_tr = memoryview(fr_tr)[HEADER_BYTES:]
                    est_tot = int(len(pay_tr) * (N_tot / max(M_b, 1)) * 1.06) + 4096
                    fb.append(pay_tr)
                    sink.write(pay_tr, max(len(pay_tr), est_tot))
                    del fr_tr

                cur_phys += nr_gr_b
        finally:
            if shuf_dir is not None and shuf_dir.exists():
                shutil.rmtree(shuf_dir, ignore_errors=True)

    total_nnz = int(rnnz_out.sum(dtype=np.uint64))
    if total_nnz != exact_nnz_sum:
        dst_lay.col_nnz_exact = False
        dst_lay.max_value = min(0xFFFFFFFF, max(dst_lay.max_value, int(rtot_st.max(initial=0))))
        dst_lt = dst_lay.c_tuple()

    hdr64 = fb.finish(dst_lt, dst_lay.src_of_stored, dst_lay.stored_of_src, N_tot, total_nnz)
    fb = None
    cnnz_st = np.minimum(cnnz_s[dst_lay.src_of_stored], N_tot).astype(np.uint64) if G_out > 0 else np.zeros(0, dtype=np.uint64)
    prov_out = build_provenance_bytes(
        origin="stream_write",
        planner="nb_dp_v1",
        preset=codec_preset,
        lay=dst_lay,
        tile_height_req=tile_height,
        enc_stats=stream_stats_acc,
    )
    aux_out = M.build_aux(
        dst_lt,
        dst_lay.src_of_stored,
        dst_lay.stored_of_src,
        N_tot,
        total_nnz,
        rlen_all,
        rnnz_out,
        rtot_st,
        cnnz_st,
        ro_validated,
        prov_out,
    )
    mv_final = int(dst_lay.max_value)
    eff_dt = final_pipe.dtype if final_pipe is not None else out_dt
    eff_p = final_pipe._materialize_quantization(max_value=mv_final) if final_pipe is not None else None
    eff_m = (
        _MultiPipelineState(
            tuple(p._materialize_quantization(max_value=mv_final) for p in final_multi.pipes),
            final_multi.pipe_of_row,
            final_multi.local_row,
            final_multi.formula_store_rows,
            final_multi.formula_out_rows,
        )
        if final_multi is not None
        else None
    )
    sink.finalize(hdr64, aux_out, shape=(N_tot, G_out), out_dt=eff_dt, pipe=eff_p, multi=eff_m)
    return src_row_counts, G_out, eff_dt, obs_order


# ---------------------------------------------------------------------------
# Atomic Commit Helper & Public `sscm.write`
# ---------------------------------------------------------------------------


def _atomic_replace_path(tmp: Path, dst: Path) -> None:
    parent = dst.resolve().parent
    old: Path | None = None
    try:
        if dst.exists():
            if dst.is_dir() or tmp.is_dir():
                old = parent / f".{dst.name}.old-{os.getpid()}-{uuid.uuid4().hex[:12]}"
                os.replace(dst, old)
        os.replace(tmp, dst)
        _fsync_dir_best_effort(parent)
        if old is not None and old.exists():
            if old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
            else:
                old.unlink()
    except BaseException:
        if old is not None and old.exists() and not dst.exists():
            try:
                os.replace(old, dst)
            except OSError:
                pass
        raise


def _resolve_dst_kind(dst: Path) -> Literal["h5ad", "zarr", "sscm"]:
    suf = dst.suffix.lower()
    if suf in (".h5ad", ".h5", ".hdf5"):
        return "h5ad"
    if suf == ".zarr":
        return "zarr"
    if suf in (".sscm", ""):
        return "sscm"
    raise ValueError(f"Unsupported destination suffix {dst.suffix!r}; expected '.h5ad', '.zarr', or '.sscm'")


def _write_sscm_matrix_to_sscm_dir(
    mat: SSCMMatrix,
    target_dir: Path,
    *,
    codec_preset: CodecPreset | None = None,
    tile_height: int | None = None,
) -> None:
    if (
        mat.is_view
        or codec_preset is not None
        or (tile_height is not None and mat._store.tile_height != int(tile_height))
    ):
        mat = mat.copy(codec_preset=codec_preset, tile_height=tile_height)
    st = mat._store
    sink = _SscmDirStreamSink(target_dir)
    try:
        sink.write(st.payload_view(), st.payload_bytes)
        sink.finalize(
            st.framed_data_view()[:HEADER_BYTES],
            st.framed_aux_view(),
            shape=(st.n_rows, st.n_cols),
            out_dt=mat.dtype,
            transposed=mat._T,
            pipe=mat._pipe,
            multi=mat._multi,
        )
    except BaseException:
        sink.close_on_error()
        raise


def _can_preserve_single_piped_source(src: _NormalizedSource, *, force_eager: bool = False) -> bool:
    """True when single source should take the pipeline- / shared-Store-preserving in-memory write path."""
    if force_eager:
        return True
    if src.in_mem_adata is not None:
        return True
    if src.in_mem_sscm is not None and not _is_pure_raw_sscm_matrix(src.in_mem_sscm):
        return True
    if src.backed_mat is not None and src.backed_mat._spec.encoding == ENCODING_TYPE and src.mode != "sscm_disk":
        return True
    if src.backed_adata is not None:
        ba = src.backed_adata
        if ba._meta.x_spec is not None and ba._meta.x_spec.encoding == ENCODING_TYPE and src.mode != "sscm_disk":
            return True
    return False


def write(
    path: str | os.PathLike[str],
    data: Any,
    *,
    overwrite: bool = False,
    convert_layers: bool = True,
    codec_preset: CodecPreset = _DEFAULT_BALANCED,
    tile_height: int | None = None,
    row_order: np.ndarray | Sequence[int] | None = None,
    streaming: bool | None = None,
    chunk_rows: int = 32768,
    validate: bool = False,
    shuffle: bool = False,
    seed: int = 0,
    join: Literal["inner", "outer"] = "inner",
) -> None:
    """Write or stream-concatenate one or more count sources to `.h5ad`, `.zarr`, or `.sscm` in `O(1 chunk)` RAM."""
    if join not in ("inner", "outer"):
        raise ValueError(f"join must be 'inner' or 'outer', got {join!r}")
    if int(chunk_rows) < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
    if shuffle and row_order is not None:
        raise ValueError("Cannot combine shuffle=True with an explicit row_order permutation")

    preset_explicit = codec_preset is not _DEFAULT_BALANCED
    eff_preset: CodecPreset = "balanced" if not preset_explicit else codec_preset
    resolve_codec_preset(eff_preset)
    opt_preset: CodecPreset | None = eff_preset if preset_explicit else None
    if tile_height is not None:
        _ = _tile_height_shift_of(tile_height)

    dst_path = Path(path)
    if dst_path.exists() and not overwrite:
        raise FileExistsError(f"Destination {dst_path} already exists (pass overwrite=True to replace)")
    dst_kind = _resolve_dst_kind(dst_path)

    sources = _normalize_sources_arg(data)
    parent = dst_path.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{dst_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"

    try:
        s0 = sources[0]

        # ------------------------------------------------------------------
        # Fast Path 1: Single unsliced `.h5ad` -> `.h5ad` unshuffled conversion
        # (Direct HDF5 C-level metadata copy + `O(1 chunk)` X & layers stream!)
        # ------------------------------------------------------------------
        if (
            streaming is not False
            and len(sources) == 1
            and not shuffle
            and row_order is None
            and dst_kind == "h5ad"
            and s0.raw_path is not None
            and not _is_sscm_dir(s0.raw_path)
            and not _is_zarr_path(s0.raw_path)
            and (s0.backed_adata is None or not s0.backed_adata.is_view)
            and (s0.backed_mat is None or not s0.backed_mat.is_view)
        ):
            import h5py

            with h5py.File(s0.raw_path, "r") as fin, h5py.File(tmp, "w") as fout:
                for k, v in fin.attrs.items():
                    fout.attrs[k] = v
                for key in fin.keys():
                    if key in ("X", "layers"):
                        continue
                    fin.copy(key, fout, name=key)

                if "X" in fin:
                    x_obj = fin["X"]
                    if (
                        str(x_obj.attrs.get("encoding-type", "")) == ENCODING_TYPE
                        and tile_height is None
                        and not preset_explicit
                    ):
                        fin.copy("X", fout, name="X")
                    else:
                        h5_sink = _H5StreamSink(fout, "X", single_chunk_hint=((s0.n_rows or 0) <= chunk_rows))
                        try:
                            _stream_encode_to_sink(
                                sources,
                                [None],
                                s0.n_cols,
                                h5_sink,
                                chunk_rows=chunk_rows,
                                shuffle=False,
                                seed=seed,
                                row_order=None,
                                codec_preset=eff_preset,
                                tile_height=tile_height,
                                validate=validate,
                                tmp_parent=parent,
                            )
                        except BaseException:
                            h5_sink.close_on_error()
                            raise

                if "layers" in fin:
                    if not convert_layers:
                        fin.copy("layers", fout, name="layers")
                    else:
                        lgrp_in = fin["layers"]
                        lgrp_out = fout.create_group("layers")
                        for ka, va in lgrp_in.attrs.items():
                            lgrp_out.attrs[ka] = va
                        for lk in lgrp_in.keys():
                            lk_s = str(lk)
                            l_obj = lgrp_in[lk_s]
                            if (
                                str(l_obj.attrs.get("encoding-type", "")) == ENCODING_TYPE
                                and tile_height is None
                                and not preset_explicit
                            ):
                                lgrp_in.copy(lk_s, lgrp_out, name=lk_s)
                                continue
                            try:
                                b_lay_mat = BackedSSCMMatrix._from_path_or_group(
                                    s0.raw_path, elem_path=f"layers/{lk_s}"
                                )
                                l_src = _normalize_single_source(b_lay_mat, multi_source=False)
                                l_sink = _H5StreamSink(
                                    lgrp_out,
                                    lk_s,
                                    single_chunk_hint=((l_src.n_rows or 0) <= chunk_rows),
                                )
                                try:
                                    _stream_encode_to_sink(
                                        [l_src],
                                        [None],
                                        l_src.n_cols,
                                        l_sink,
                                        chunk_rows=chunk_rows,
                                        shuffle=False,
                                        seed=seed,
                                        row_order=None,
                                        codec_preset=eff_preset,
                                        tile_height=tile_height,
                                        validate=validate,
                                        tmp_parent=parent,
                                    )
                                except BaseException:
                                    l_sink.close_on_error()
                                    raise
                            except (NonCountInputError, ValueError):
                                if lk_s in lgrp_out:
                                    del lgrp_out[lk_s]
                                lgrp_in.copy(lk_s, lgrp_out, name=lk_s)

                fout.flush()
            if validate:
                with h5py.File(tmp, "r") as fv:
                    if "X" in fv and str(fv["X"].attrs.get("encoding-type", "")) == ENCODING_TYPE:
                        read_elem(fv["X"], verify_checksum=True, validate=True)
                    if "layers" in fv:
                        for lk in fv["layers"].keys():
                            if str(fv["layers"][lk].attrs.get("encoding-type", "")) == ENCODING_TYPE:
                                read_elem(fv["layers"][lk], verify_checksum=True, validate=True)
            _atomic_replace_path(tmp, dst_path)
            return

        # ------------------------------------------------------------------
        # Fast Path 2: Single source in-memory / non-raw TransformPipeline / `streaming=False`
        # ------------------------------------------------------------------
        if (
            len(sources) == 1
            and (streaming is not True or (s0.in_mem_adata is not None) or (s0.in_mem_sscm is not None and not _is_pure_raw_sscm_matrix(s0.in_mem_sscm)))
            and _can_preserve_single_piped_source(s0, force_eager=(streaming is False))
        ):
            if s0.in_mem_adata is not None or s0.backed_adata is not None:
                _ensure_anndata_support()
                import anndata as ad

                if s0.in_mem_adata is not None:
                    adata_obj = s0.in_mem_adata
                else:
                    assert s0.backed_adata is not None
                    ba = s0.backed_adata
                    if convert_layers:
                        adata_obj = ba.to_memory()
                    else:
                        x_m = ba.X.to_memory() if ba.X is not None else None
                        raw_layers: dict[str, Any] = {}
                        for lk in ba._meta.layer_specs:
                            l_sp = ba._meta.layer_specs[lk]
                            if l_sp.encoding == ENCODING_TYPE:
                                raw_layers[lk] = ba.layers[lk].to_memory()
                            else:
                                raw_l = ba._meta.read_sub_elem(f"layers/{lk}")
                                if ba._row_idx is not None:
                                    raw_l = raw_l[ba._row_idx, :]
                                if ba._col_idx is not None:
                                    raw_l = raw_l[:, ba._col_idx]
                                raw_layers[lk] = raw_l
                        adata_obj = ad.AnnData(
                            X=x_m,
                            obs=ba.obs.copy(),
                            var=ba.var.copy(),
                            uns=dict(ba.uns),
                            obsm={k: (v.copy() if hasattr(v, "copy") else v) for k, v in ba.obsm.items()},
                            varm={k: (v.copy() if hasattr(v, "copy") else v) for k, v in ba.varm.items()},
                            obsp={k: (v.copy() if hasattr(v, "copy") else v) for k, v in ba.obsp.items()},
                            varp={k: (v.copy() if hasattr(v, "copy") else v) for k, v in ba.varp.items()},
                            layers=raw_layers,
                        )
                        if ba.raw is not None:
                            try:
                                adata_obj.raw = ba.raw.to_memory()
                            except Exception:
                                pass

                if shuffle:
                    perm = np.random.default_rng(seed).permutation(adata_obj.n_obs)
                    adata_obj = adata_obj[perm, :].copy()
                elif adata_obj.is_view:
                    adata_obj = adata_obj.copy()
                else:
                    adata_obj = ad.AnnData(
                        X=adata_obj.X,
                        obs=adata_obj.obs,
                        var=adata_obj.var,
                        uns=dict(adata_obj.uns),
                        obsm=dict(adata_obj.obsm),
                        varm=dict(adata_obj.varm),
                        obsp=dict(adata_obj.obsp),
                        varp=dict(adata_obj.varp),
                        layers=dict(adata_obj.layers),
                        raw=adata_obj.raw,
                    )

                orig_x = adata_obj.X
                x_was_converted = False
                if orig_x is not None and not isinstance(orig_x, SSCMMatrix):
                    adata_obj.X = SSCMMatrix(
                        orig_x,
                        codec_preset=eff_preset,
                        tile_height=tile_height,
                        row_order=row_order,
                        validate=validate,
                    )
                    x_was_converted = True
                elif isinstance(orig_x, SSCMMatrix) and row_order is not None:
                    adata_obj.X = SSCMMatrix(
                        orig_x,
                        codec_preset=opt_preset,
                        tile_height=tile_height,
                        row_order=row_order,
                        validate=validate,
                    )

                if convert_layers:
                    for lk in list(adata_obj.layers.keys()):
                        lv = adata_obj.layers[lk]
                        if lv is None or isinstance(lv, SSCMMatrix):
                            continue
                        shared_with_x = False
                        if isinstance(adata_obj.X, SSCMMatrix) and row_order is None:
                            if lv is orig_x:
                                shared_with_x = True
                            elif (
                                sp.issparse(orig_x)
                                and sp.issparse(lv)
                                and orig_x.format == "csr"
                                and lv.format == "csr"
                                and orig_x.shape == lv.shape
                                and orig_x.nnz == lv.nnz
                                and (orig_x.indptr is lv.indptr or np.array_equal(orig_x.indptr, lv.indptr))
                                and (orig_x.indices is lv.indices or np.array_equal(orig_x.indices, lv.indices))
                                and (orig_x.data is lv.data or np.array_equal(orig_x.data, lv.data))
                            ):
                                shared_with_x = True
                            elif (
                                sp.issparse(lv)
                                and lv.format == "csr"
                                and not adata_obj.X.has_index_view
                                and not adata_obj.X._T
                                and not adata_obj.X._store.has_row_order
                                and lv.shape == adata_obj.X._store.shape
                                and lv.nnz == adata_obj.X._store.nnz
                            ):
                                raw_ref = SSCMMatrix(adata_obj.X._store, dtype=lv.dtype)
                                same_raw = True
                                for r0_chk, r1_chk in raw_ref.chunk_ranges(axis=0):
                                    c_ref = raw_ref[r0_chk:r1_chk].tocsr()
                                    c_lv = lv[r0_chk:r1_chk].tocsr()
                                    c_lv.sort_indices()
                                    if (
                                        c_ref.nnz != c_lv.nnz
                                        or not np.array_equal(c_ref.indptr, c_lv.indptr)
                                        or not np.array_equal(c_ref.indices, c_lv.indices)
                                        or not np.array_equal(c_ref.data, c_lv.data)
                                    ):
                                        same_raw = False
                                        break
                                shared_with_x = same_raw
                        if shared_with_x and isinstance(adata_obj.X, SSCMMatrix):
                            l_dt = np.dtype(lv.dtype)
                            if l_dt == np.dtype("float16"):
                                l_dt = np.dtype("float32")
                            adata_obj.layers[lk] = SSCMMatrix(adata_obj.X._store, dtype=l_dt)
                        elif x_was_converted or sp.issparse(lv) or isinstance(lv, np.ndarray):
                            try:
                                adata_obj.layers[lk] = SSCMMatrix(
                                    lv,
                                    codec_preset=eff_preset,
                                    tile_height=tile_height,
                                    row_order=row_order,
                                    validate=validate,
                                )
                            except NonCountInputError:
                                pass

                _compact_anndata_sscm_inplace(adata_obj, codec_preset=opt_preset, tile_height=tile_height)
                if validate:
                    if isinstance(adata_obj.X, SSCMMatrix):
                        adata_obj.X.store.validate()
                    for lv_chk in adata_obj.layers.values():
                        if isinstance(lv_chk, SSCMMatrix):
                            lv_chk.store.validate()
                if dst_kind == "sscm":
                    if not isinstance(adata_obj.X, SSCMMatrix):
                        raise ValueError("Cannot write AnnData with X=None to a standalone '.sscm' store")
                    _write_sscm_matrix_to_sscm_dir(adata_obj.X, tmp)
                elif dst_kind == "h5ad":
                    adata_obj.write_h5ad(tmp)
                else:
                    adata_obj.write_zarr(tmp)
                _atomic_replace_path(tmp, dst_path)
                return

            # Single bare matrix (`SSCMMatrix`, `BackedSSCMMatrix`, `Store`, sparse/dense with `streaming=False`)
            if s0.in_mem_sscm is not None:
                mat_obj = s0.in_mem_sscm
            elif s0.backed_mat is not None:
                mat_obj = s0.backed_mat.to_memory()
            elif s0.store is not None:
                mat_obj = SSCMMatrix(s0.store)
            else:
                assert s0.csr_iter_fn is not None
                mat_obj = SSCMMatrix.from_csr_chunks(
                    lambda: s0.csr_iter_fn(chunk_rows),  # type: ignore[misc]
                    n_cols=s0.n_cols,
                    dtype=s0.dtype,
                    codec_preset=eff_preset,
                    tile_height=tile_height,
                    validate=validate,
                )

            if shuffle:
                perm = np.random.default_rng(seed).permutation(mat_obj.shape[0])
                mat_obj = mat_obj[perm, :].copy(codec_preset=opt_preset, tile_height=tile_height)
            elif row_order is not None:
                mat_obj = SSCMMatrix(
                    mat_obj,
                    codec_preset=opt_preset,
                    tile_height=tile_height,
                    row_order=row_order,
                    validate=validate,
                )
            elif (
                mat_obj.is_view
                or opt_preset is not None
                or (tile_height is not None and mat_obj._store.tile_height != int(tile_height))
            ):
                mat_obj = mat_obj.copy(codec_preset=opt_preset, tile_height=tile_height)
            if validate:
                mat_obj.store.validate()

            if dst_kind == "sscm":
                _write_sscm_matrix_to_sscm_dir(mat_obj, tmp)
            elif dst_kind == "h5ad":
                _ensure_anndata_support()
                import anndata as ad
                import h5py
                import pandas as pd

                with h5py.File(tmp, "w") as fout:
                    fout.attrs["encoding-type"] = "anndata"
                    fout.attrs["encoding-version"] = "0.1.0"
                    write_elem(fout, "X", mat_obj, validate=validate)
                    ad.io.write_elem(fout, "obs", pd.DataFrame(index=[str(i) for i in range(mat_obj.shape[0])]))
                    ad.io.write_elem(fout, "var", pd.DataFrame(index=[str(j) for j in range(mat_obj.shape[1])]))
            else:
                _ensure_anndata_support()
                import anndata as ad
                import pandas as pd
                import zarr

                zroot = zarr.open_group(str(tmp), mode="w")
                zroot.attrs["encoding-type"] = "anndata"
                zroot.attrs["encoding-version"] = "0.1.0"
                write_elem(zroot, "X", mat_obj, validate=validate)
                ad.io.write_elem(zroot, "obs", pd.DataFrame(index=[str(i) for i in range(mat_obj.shape[0])]))
                ad.io.write_elem(zroot, "var", pd.DataFrame(index=[str(j) for j in range(mat_obj.shape[1])]))
            _atomic_replace_path(tmp, dst_path)
            return

        # ------------------------------------------------------------------
        # General Unified Streaming Path (`1..K` sources, `O(1 chunk)` RAM,
        # `.h5ad` / `.zarr` / `.sscm`, `inner` / `outer`, `shuffle` / `row_order`)
        # ------------------------------------------------------------------
        G_opt, out_var, col_maps = _align_var_and_cols(sources, join=join)

        if dst_kind == "sscm":
            sscm_sink = _SscmDirStreamSink(tmp)
            try:
                _stream_encode_to_sink(
                    sources,
                    col_maps,
                    G_opt,
                    sscm_sink,
                    chunk_rows=chunk_rows,
                    shuffle=shuffle,
                    seed=seed,
                    row_order=row_order,
                    codec_preset=eff_preset,
                    tile_height=tile_height,
                    validate=validate,
                    tmp_parent=parent,
                )
            except BaseException:
                sscm_sink.close_on_error()
                raise
            if validate:
                _read_sscm_dir_elem(tmp, verify_checksum=True, validate=True)
            _atomic_replace_path(tmp, dst_path)
            return

        _ensure_anndata_support()
        import anndata as ad
        import pandas as pd

        single_hint = (
            not shuffle
            and row_order is None
            and len(sources) == 1
            and sources[0].n_rows is not None
            and int(sources[0].n_rows) <= int(chunk_rows)
        )

        if dst_kind == "h5ad":
            import h5py

            with h5py.File(tmp, "w") as fout:
                fout.attrs["encoding-type"] = "anndata"
                fout.attrs["encoding-version"] = "0.1.0"
                h5_sink = _H5StreamSink(fout, "X", single_chunk_hint=single_hint)
                try:
                    row_counts, G_out, _, order = _stream_encode_to_sink(
                        sources,
                        col_maps,
                        G_opt,
                        h5_sink,
                        chunk_rows=chunk_rows,
                        shuffle=shuffle,
                        seed=seed,
                        row_order=row_order,
                        codec_preset=eff_preset,
                        tile_height=tile_height,
                        validate=validate,
                        tmp_parent=parent,
                    )
                except BaseException:
                    h5_sink.close_on_error()
                    raise
                out_obs = _build_concat_obs(sources, row_counts, join=join, order=order)
                eff_var = out_var if out_var is not None else pd.DataFrame(index=[str(j) for j in range(G_out)])
                ad.io.write_elem(fout, "obs", out_obs)
                ad.io.write_elem(fout, "var", eff_var)
                _write_preserved_single_source_annotations(
                    fout,
                    sources,
                    order,
                    dst_kind="h5ad",
                    convert_layers=convert_layers,
                    codec_preset=eff_preset,
                    tile_height=tile_height,
                    row_order=row_order,
                    chunk_rows=chunk_rows,
                    shuffle=shuffle,
                    seed=seed,
                    validate=validate,
                    tmp_parent=parent,
                )
                fout.flush()
        else:
            import zarr

            zroot = zarr.open_group(str(tmp), mode="w")
            zroot.attrs["encoding-type"] = "anndata"
            zroot.attrs["encoding-version"] = "0.1.0"
            z_sink = _ZarrStreamSink(zroot, "X")
            try:
                row_counts, G_out, _, order = _stream_encode_to_sink(
                    sources,
                    col_maps,
                    G_opt,
                    z_sink,
                    chunk_rows=chunk_rows,
                    shuffle=shuffle,
                    seed=seed,
                    row_order=row_order,
                    codec_preset=eff_preset,
                    tile_height=tile_height,
                    validate=validate,
                    tmp_parent=parent,
                )
            except BaseException:
                z_sink.close_on_error()
                raise
            out_obs = _build_concat_obs(sources, row_counts, join=join, order=order)
            eff_var = out_var if out_var is not None else pd.DataFrame(index=[str(j) for j in range(G_out)])
            ad.io.write_elem(zroot, "obs", out_obs)
            ad.io.write_elem(zroot, "var", eff_var)
            _write_preserved_single_source_annotations(
                zroot,
                sources,
                order,
                dst_kind="zarr",
                convert_layers=convert_layers,
                codec_preset=eff_preset,
                tile_height=tile_height,
                row_order=row_order,
                chunk_rows=chunk_rows,
                shuffle=shuffle,
                seed=seed,
                validate=validate,
                tmp_parent=parent,
            )

        _atomic_replace_path(tmp, dst_path)
    except BaseException:
        if tmp.exists():
            if tmp.is_dir():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        raise


def _write_preserved_single_source_annotations(
    root_out: Any,
    sources: list[_NormalizedSource],
    order: np.ndarray | None,
    *,
    dst_kind: Literal["h5ad", "zarr"] = "h5ad",
    convert_layers: bool = True,
    codec_preset: CodecPreset = "balanced",
    tile_height: int | None = None,
    row_order: np.ndarray | Sequence[int] | None = None,
    chunk_rows: int = 32768,
    shuffle: bool = False,
    seed: int = 0,
    validate: bool = False,
    tmp_parent: Path | None = None,
) -> None:
    """Preserve `layers`, `uns`, `obsm`, `varm`, `obsp`, `varp`, and `raw` for single-source AnnData writes."""
    if len(sources) != 1:
        return
    if tmp_parent is None:
        tmp_parent = Path(tempfile.gettempdir())
    import anndata as ad

    s0 = sources[0]
    if s0.backed_adata is not None:
        ba = s0.backed_adata
        if len(ba._meta.layer_specs) > 0:
            lgrp_out = _create_subgroup(root_out, "layers")
            for lk, b_layer in ba.layers.items():
                want_stream_sscm = convert_layers or (b_layer._spec.encoding == ENCODING_TYPE)
                if want_stream_sscm:
                    try:
                        l_src = _normalize_single_source(b_layer, multi_source=False)
                        l_sink: _H5StreamSink | _ZarrStreamSink = (
                            _H5StreamSink(
                                lgrp_out,
                                lk,
                                single_chunk_hint=(
                                    not shuffle and row_order is None and (l_src.n_rows or 0) <= chunk_rows
                                ),
                            )
                            if dst_kind == "h5ad"
                            else _ZarrStreamSink(lgrp_out, lk)
                        )
                        try:
                            _stream_encode_to_sink(
                                [l_src],
                                [None],
                                l_src.n_cols,
                                l_sink,
                                chunk_rows=chunk_rows,
                                shuffle=shuffle,
                                seed=seed,
                                row_order=row_order,
                                codec_preset=codec_preset,
                                tile_height=tile_height,
                                validate=validate,
                                tmp_parent=tmp_parent,
                            )
                            continue
                        except BaseException:
                            l_sink.close_on_error()
                            raise
                    except NonCountInputError:
                        pass
                raw_lv = ba._meta.read_sub_elem(f"layers/{lk}")
                if ba._row_idx is not None:
                    raw_lv = raw_lv[ba._row_idx, :]
                if ba._col_idx is not None:
                    raw_lv = raw_lv[:, ba._col_idx]
                if order is not None:
                    raw_lv = raw_lv[order, :]
                ad.io.write_elem(lgrp_out, lk, raw_lv)

        if ba._meta.has_uns:
            ad.io.write_elem(root_out, "uns", dict(ba.uns))
        if len(ba.obsm) > 0:
            obsm_d = {}
            for k, v in ba.obsm.items():
                if order is not None:
                    obsm_d[k] = v.iloc[order] if hasattr(v, "iloc") else v[order]
                else:
                    obsm_d[k] = v
            ad.io.write_elem(root_out, "obsm", obsm_d)
        if len(ba.varm) > 0:
            ad.io.write_elem(root_out, "varm", dict(ba.varm))
        if len(ba._meta.obsp_keys) > 0:
            obsp_d = {}
            for k, p_mat in ba.obsp.items():
                if order is not None:
                    p_mat = p_mat[order, :][:, order]
                obsp_d[k] = p_mat
            ad.io.write_elem(root_out, "obsp", obsp_d)
        if len(ba._meta.varp_keys) > 0:
            ad.io.write_elem(root_out, "varp", dict(ba.varp))
        if ba._meta.has_raw:
            raw_ad = ba._meta.read_sub_elem("raw")
            if hasattr(raw_ad, "to_adata"):
                raw_ad = raw_ad.to_adata()
            if isinstance(raw_ad, ad.AnnData):
                if ba._row_idx is not None:
                    raw_ad = raw_ad[ba._row_idx, :].copy()
                if order is not None:
                    raw_ad = raw_ad[order, :].copy()
                _compact_anndata_sscm_inplace(raw_ad)
                ad.io.write_elem(root_out, "raw", raw_ad)
    elif s0.in_mem_adata is not None:
        ia = s0.in_mem_adata
        if len(ia.layers) > 0:
            lgrp_out = _create_subgroup(root_out, "layers")
            for lk, lv in ia.layers.items():
                lv_out = lv[order, :] if order is not None else lv
                if isinstance(lv_out, SSCMMatrix):
                    write_elem(lgrp_out, lk, lv_out, tile_height=tile_height, validate=validate)
                elif convert_layers and (sp.issparse(lv_out) or isinstance(lv_out, np.ndarray)):
                    try:
                        m_lv = SSCMMatrix(
                            lv_out,
                            codec_preset=codec_preset,
                            tile_height=tile_height,
                            row_order=row_order,
                            validate=validate,
                        )
                        write_elem(lgrp_out, lk, m_lv, validate=validate)
                    except NonCountInputError:
                        ad.io.write_elem(lgrp_out, lk, lv_out)
                else:
                    ad.io.write_elem(lgrp_out, lk, lv_out)
        if len(ia.uns) > 0:
            ad.io.write_elem(root_out, "uns", dict(ia.uns))
        if len(ia.obsm) > 0:
            obsm_d = {
                k: ((v.iloc[order] if hasattr(v, "iloc") else v[order]) if order is not None else v)
                for k, v in ia.obsm.items()
            }
            ad.io.write_elem(root_out, "obsm", obsm_d)
        if len(ia.varm) > 0:
            ad.io.write_elem(root_out, "varm", dict(ia.varm))
        if len(ia.obsp) > 0:
            obsp_d = {
                k: (v[order, :][:, order] if order is not None else v)
                for k, v in ia.obsp.items()
            }
            ad.io.write_elem(root_out, "obsp", obsp_d)
        if len(ia.varp) > 0:
            ad.io.write_elem(root_out, "varp", dict(ia.varp))
        if ia.raw is not None:
            raw_ad = ia.raw.to_adata()
            if order is not None:
                raw_ad = raw_ad[order, :].copy()
            _compact_anndata_sscm_inplace(raw_ad)
            ad.io.write_elem(root_out, "raw", raw_ad)


# ---------------------------------------------------------------------------
# Group-Target `O(1 chunk)` Streaming Concatenation (`anndata.concat_on_disk`)
# ---------------------------------------------------------------------------


def _reindex_pipe_cols_zero_fill(
    p: TransformPipeline,
    col_indexer: np.ndarray | None,
    G_out: int,
) -> TransformPipeline:
    if col_indexer is None:
        return p
    if bool(np.all(col_indexer >= 0)):
        return p.slice_pipeline(None, col_indexer, trusted=True)

    valid_mask = col_indexer >= 0
    valid_vals = col_indexer[valid_mask]

    def _pad_col_vec(v: np.ndarray) -> np.ndarray:
        out = np.zeros(G_out, dtype=np.float64)
        out[valid_mask] = v[valid_vals]
        return _ro_f64(out)

    def _pad_offset_cols(off: OffsetTerm | None) -> OffsetTerm | None:
        if off is None:
            return None
        if isinstance(off, LowRankOffset):
            v_new = np.zeros((G_out, off.rank), dtype=np.float64)
            v_new[valid_mask] = off.v[valid_vals]
            return LowRankOffset(off.u, v_new)
        if isinstance(off, GroupOffset):
            t_new = np.zeros((off.n_groups, G_out), dtype=np.float64)
            t_new[:, valid_mask] = off.table[:, valid_vals]
            return GroupOffset(off.group_id, t_new, off.row_scale)
        return CompositeOffset(tuple(_pad_offset_cols(t) for t in off.terms))  # type: ignore[arg-type]

    ops_new = tuple(
        NonzeroOp(op.code, op.arg, op.arg2, _pad_col_vec(op.vec))  # type: ignore[arg-type]
        if op.code == OP_COLMUL and op.vec is not None
        else op
        for op in p.ops
    )
    cp_new = None if p.c_post is None else _pad_col_vec(p.c_post)
    return TransformPipeline(ops_new, p.r_post, cp_new, _pad_offset_cols(p.offset), p.dtype)


def _read_p_grp_pipelines(
    p_grp: Any | None,
    *,
    dt: np.dtype,
    mv_st: int,
    r_norm: np.ndarray | None,
    c_norm: np.ndarray | None,
) -> tuple[tuple[TransformPipeline, ...], np.ndarray | None, tuple[np.ndarray, ...] | None]:
    return _deserialize_pipeline_group(p_grp, dt=dt, mv_st=mv_st, row_sel=r_norm, c_norm=c_norm)


def _extract_backed_pipelines(
    bm: BackedSSCMMatrix,
) -> tuple[tuple[TransformPipeline, ...], np.ndarray | None, tuple[np.ndarray, ...] | None] | None:
    spec = bm._spec
    if spec.encoding != ENCODING_TYPE or bm._T or spec.base_transposed:
        return None

    r_norm = bm._row_idx
    c_norm = bm._col_idx
    dt = bm.dtype

    if spec.kind == "sscm_dir":
        assert spec.path is not None
        _, _, bt, has_pipe = _inspect_sscm_dir_meta(spec.path)
        if bt:
            return None
        with open(spec.path / "aux.bin", "rb") as fa:
            hdr72 = fa.read(72)
        mv_st = int(struct.unpack_from("<I", hdr72, 64)[0]) if len(hdr72) >= 68 else 0
        if not has_pipe:
            return _read_p_grp_pipelines(None, dt=dt, mv_st=mv_st, r_norm=r_norm, c_norm=c_norm)
        import zarr

        p_grp = zarr.open_group(str(spec.path / "pipeline.zarr"), mode="r")
        return _read_p_grp_pipelines(p_grp, dt=dt, mv_st=mv_st, r_norm=r_norm, c_norm=c_norm)

    def _from_group(grp: Any) -> tuple[tuple[TransformPipeline, ...], np.ndarray | None, tuple[np.ndarray, ...] | None] | None:
        if bool(grp.attrs.get("transposed", False)):
            return None
        src_grp = grp
        if _is_zarr_group(grp) and "aux" not in grp and "sscm_store_ref" in grp.attrs:
            import zarr

            root = zarr.open_group(store=grp.store, mode="r")
            src_grp = root[str(grp.attrs["sscm_store_ref"]).lstrip("/")]
        hdr72 = bytes(np.asarray(src_grp["aux"][:72], dtype=np.uint8))
        mv_st = int(struct.unpack_from("<I", hdr72, 64)[0]) if len(hdr72) >= 68 else 0
        p_grp = grp["pipeline"] if "pipeline" in grp else None
        return _read_p_grp_pipelines(p_grp, dt=dt, mv_st=mv_st, r_norm=r_norm, c_norm=c_norm)

    if spec.kind == "group":
        return _from_group(spec.group)
    if spec.kind == "h5":
        import h5py

        assert spec.path is not None
        with h5py.File(spec.path, "r") as f:
            grp = f[spec.elem_path] if spec.elem_path else f
            return _from_group(grp)
    if spec.kind == "zarr":
        import zarr

        assert spec.path is not None
        root = zarr.open_group(str(spec.path), mode="r")
        grp = root[spec.elem_path] if spec.elem_path else root
        return _from_group(grp)
    return None


def _stream_concat_to_group(
    output_group: Any,
    output_path: str,
    arrays: Sequence[Any],
    reindexers: Sequence[Any] | None = None,
    axis: int = 0,
    fill_value: Any = None,
    *,
    chunk_rows: int = 32768,
) -> bool:
    """Stream-concatenate SSCM inputs along `axis=0` (`fill_value=0`) directly into `output_group[output_path]`."""
    if axis != 0 or len(arrays) == 0:
        return False
    if fill_value is not None and fill_value != 0:
        return False

    is_zarr_out = _is_zarr_group(output_group)
    if is_zarr_out and _resolve_local_zarr_node_dir(output_group) is None:
        return False

    norm_sources: list[_NormalizedSource] = []
    col_maps: list[np.ndarray | None] = []
    src_pipes_raw: list[tuple[TransformPipeline, ...]] = []
    src_pors: list[np.ndarray | None] = []
    src_f_rows: list[tuple[np.ndarray, ...] | None] = []
    col_indexers: list[np.ndarray | None] = []
    src_row_counts: list[int] = []
    src_dtypes: list[np.dtype] = []

    eff_reindexers: Sequence[Any] = [None] * len(arrays) if reindexers is None else reindexers
    if len(eff_reindexers) != len(arrays):
        raise ValueError(f"reindexers length {len(eff_reindexers)} != len(arrays)={len(arrays)}")

    G_out: int | None = None

    for raw_a, ri in zip(arrays, eff_reindexers, strict=True):
        a = raw_a
        if not isinstance(a, (SSCMMatrix, BackedSSCMMatrix)):
            cls_mod = type(a).__module__
            if cls_mod.startswith(("h5py", "zarr")) and str(getattr(a, "attrs", {}).get("encoding-type", "")) == ENCODING_TYPE:
                a = BackedSSCMMatrix._from_path_or_group(a)
            else:
                return False

        R_i, C_i = int(a.shape[0]), int(a.shape[1])
        dt_i = np.dtype(a.dtype)

        if ri is None or getattr(ri, "no_change", False):
            c_idx: np.ndarray | None = None
            G_i = C_i
        elif hasattr(ri, "idx"):
            c_idx = np.ascontiguousarray(ri.idx, dtype=np.int64)
            G_i = len(c_idx)
        elif isinstance(ri, np.ndarray):
            c_idx = np.ascontiguousarray(ri, dtype=np.int64)
            G_i = len(c_idx)
        else:
            return False

        if c_idx is not None and len(c_idx) > 0 and (int(c_idx.min()) < -1 or int(c_idx.max()) >= C_i):
            raise IndexError(f"Column reindex entries out of bounds for source with {C_i} columns")

        if G_out is None:
            G_out = G_i
        elif G_i != G_out:
            raise ValueError(f"Column count mismatch across sources in _stream_concat_to_group: {G_out} vs {G_i}")

        if isinstance(a, SSCMMatrix):
            if a._T:
                return False
            base_c_idx = a._col_idx
            if a._multi is None:
                base_r_idx = a._row_idx
                pipes_i: tuple[TransformPipeline, ...] = (a._pipe,)
                por_i: np.ndarray | None = None
                f_rows_i: tuple[np.ndarray, ...] | None = None
            else:
                m_st = a._multi
                if all(np.array_equal(fs, fo) for fs, fo in zip(m_st.formula_store_rows, m_st.formula_out_rows, strict=True)):
                    base_r_idx = None
                else:
                    r_map = np.empty(R_i, dtype=np.int64)
                    for fs, fo in zip(m_st.formula_store_rows, m_st.formula_out_rows, strict=True):
                        r_map[fo] = fs
                    base_r_idx = r_map
                pipes_i = m_st.pipes
                por_i = m_st.pipe_of_row
                f_rows_i = m_st.formula_out_rows

            if c_idx is None:
                eff_src_c = base_c_idx
                eff_cmap = None
            else:
                valid_m = c_idx >= 0
                kept_m = c_idx[valid_m]
                eff_src_c = np.ascontiguousarray(kept_m if base_c_idx is None else base_c_idx[kept_m], dtype=np.int64)
                eff_cmap = np.ascontiguousarray(np.flatnonzero(valid_m), dtype=np.int32)

            norm_sources.append(
                _NormalizedSource(
                    mode="sscm_ram",
                    n_rows=R_i,
                    n_cols=C_i,
                    dtype=dt_i,
                    store=a._store,
                    row_idx=base_r_idx,
                    col_idx=eff_src_c,
                    in_mem_sscm=a,
                )
            )
            col_maps.append(eff_cmap)
        else:
            ext = _extract_backed_pipelines(a)
            if ext is None:
                return False
            pipes_i, por_i, f_rows_i = ext
            base_c_idx = a._col_idx
            if c_idx is None:
                eff_src_c = base_c_idx
                eff_cmap = None
            else:
                valid_m = c_idx >= 0
                kept_m = c_idx[valid_m]
                eff_src_c = np.ascontiguousarray(kept_m if base_c_idx is None else base_c_idx[kept_m], dtype=np.int64)
                eff_cmap = np.ascontiguousarray(np.flatnonzero(valid_m), dtype=np.int32)

            norm_sources.append(
                _NormalizedSource(
                    mode="sscm_disk",
                    n_rows=R_i,
                    n_cols=C_i,
                    dtype=dt_i,
                    row_idx=a._row_idx,
                    col_idx=eff_src_c,
                    backed_mat=a,
                )
            )
            col_maps.append(eff_cmap)

        src_pipes_raw.append(pipes_i)
        src_pors.append(por_i)
        src_f_rows.append(f_rows_i)
        col_indexers.append(c_idx)
        src_row_counts.append(R_i)
        src_dtypes.append(dt_i)

    assert G_out is not None
    N_tot = sum(src_row_counts)
    raw_dt = np.result_type(*src_dtypes) if src_dtypes else np.dtype("float32")
    out_dt = np.dtype("float32") if raw_dt == np.dtype("float16") else np.dtype(raw_dt)

    reindexed_src_pipes: list[tuple[TransformPipeline, ...]] = [
        tuple(_reindex_pipe_cols_zero_fill(p, c_idx, G_out) for p in ps)
        for ps, c_idx in zip(src_pipes_raw, col_indexers, strict=True)
    ]

    if all(por_i is None for por_i in src_pors):
        u_pipes, por_out, f_rows_out = coalesce_stacked_pipelines(
            [ps[0] for ps in reindexed_src_pipes], src_row_counts, G_out, out_dt
        )
        if por_out is None:
            final_pipe: TransformPipeline = u_pipes[0]
            final_multi: _MultiPipelineState | None = None
        else:
            assert f_rows_out is not None
            local_row = np.empty(N_tot, dtype=np.int64)
            for fr in f_rows_out:
                local_row[fr] = np.arange(len(fr), dtype=np.int64)
            local_row.setflags(write=False)
            final_pipe = u_pipes[0]
            final_multi = _MultiPipelineState(u_pipes, por_out, local_row, f_rows_out, f_rows_out)
    else:
        part_pipes: list[TransformPipeline] = []
        part_rows: list[np.ndarray] = []
        r_off = 0
        for ps, por_s, f_rows_s, nr in zip(reindexed_src_pipes, src_pors, src_f_rows, src_row_counts, strict=True):
            if por_s is None:
                part_pipes.append(ps[0])
                part_rows.append(np.arange(r_off, r_off + nr, dtype=np.int64))
            else:
                assert f_rows_s is not None
                for pid in range(len(ps)):
                    part_pipes.append(ps[pid])
                    part_rows.append(f_rows_s[pid] + r_off)
            r_off += nr
        p_counts = [len(r) for r in part_rows]
        u_pipes_v, por_v, f_rows_v = coalesce_stacked_pipelines(part_pipes, p_counts, G_out, out_dt)
        virt_to_real = np.concatenate(part_rows) if part_rows else np.zeros(0, dtype=np.int64)
        real_to_virt = np.empty_like(virt_to_real)
        if len(virt_to_real) > 0:
            real_to_virt[virt_to_real] = np.arange(len(virt_to_real), dtype=np.int64)
        if por_v is None:
            final_pipe = (
                u_pipes_v[0].slice_pipeline(real_to_virt, None, trusted=True) if len(real_to_virt) > 0 else u_pipes_v[0]
            )
            final_multi = None
        else:
            assert f_rows_v is not None
            P = len(u_pipes_v)
            real_por = np.ascontiguousarray(por_v[real_to_virt], dtype=np.int32)
            real_por.setflags(write=False)
            real_loc = np.empty(len(virt_to_real), dtype=np.int64)
            final_pipes: list[TransformPipeline] = []
            final_f_rows: list[np.ndarray] = []
            for pid in range(P):
                vr = f_rows_v[pid]
                rr = virt_to_real[vr]
                ord_r = np.argsort(rr, kind="mergesort")
                rr_sorted = np.ascontiguousarray(rr[ord_r], dtype=np.int64)
                rr_sorted.setflags(write=False)
                real_loc[rr_sorted] = np.arange(len(rr_sorted), dtype=np.int64)
                final_pipes.append(u_pipes_v[pid].slice_pipeline(ord_r, None, trusted=True))
                final_f_rows.append(rr_sorted)
            real_loc.setflags(write=False)
            final_pipe = final_pipes[0]
            final_multi = _MultiPipelineState(
                tuple(final_pipes), real_por, real_loc, tuple(final_f_rows), tuple(final_f_rows)
            )

    step = max(1, int(chunk_rows))
    if is_zarr_out:
        z_sink = _ZarrStreamSink(output_group, output_path)
        try:
            _stream_encode_to_sink(
                norm_sources,
                col_maps,
                G_out,
                z_sink,
                chunk_rows=step,
                shuffle=False,
                seed=0,
                row_order=None,
                tile_height=None,
                validate=False,
                tmp_parent=z_sink.grp_dir,
                final_pipe=final_pipe,
                final_multi=final_multi,
            )
        except BaseException:
            z_sink.close_on_error()
            raise
    else:
        h5_sink = _H5StreamSink(output_group, output_path, single_chunk_hint=(N_tot <= step))
        try:
            _stream_encode_to_sink(
                norm_sources,
                col_maps,
                G_out,
                h5_sink,
                chunk_rows=step,
                shuffle=False,
                seed=0,
                row_order=None,
                tile_height=None,
                validate=False,
                tmp_parent=Path(tempfile.gettempdir()),
                final_pipe=final_pipe,
                final_multi=final_multi,
            )
        except BaseException:
            h5_sink.close_on_error()
            raise
    return True
