"""Scverse (`anndata`, `fast-array-utils`, `scanpy`) runtime dispatch & I/O registration helpers.

When running against Scverse versions that already include native `cscm` support (such as the
`cscm` branches of `anndata`, `fast-array-utils`, and `scanpy`), all `@singledispatch` and
`IOSpec("cscm_matrix", "1.0.0")` hooks are registered automatically on import of those packages.

Calling `cscm.scverse.register_all()` also registers the same `@singledispatch` and `IOSpec`
hooks dynamically on unmodified upstream releases of `fast-array-utils`, `anndata`, and `scanpy`.
"""

from __future__ import annotations

from importlib.util import find_spec
from types import MappingProxyType
from typing import Any

import numpy as np

from ._io import ENCODING_TYPE, ENCODING_VERSION, read_elem, read_rows, write_elem
from ._matrix import CSCMMatrix

_REGISTERED: set[str] = set()


def register_fast_array_utils() -> bool:
    """Register `CSCMMatrix` with `fast-array-utils` `conv` and `stats` singledispatch functions."""
    if "fast_array_utils" in _REGISTERED:
        return True
    if not find_spec("fast_array_utils"):
        return False

    from fast_array_utils.conv._to_dense import to_dense_
    from fast_array_utils.stats._generic_ops import _dtype_kw, generic_op
    from fast_array_utils.stats._is_constant import is_constant_
    from fast_array_utils.stats._power import _power

    if CSCMMatrix not in to_dense_.registry:

        @to_dense_.register(CSCMMatrix)
        def _to_dense_cscm(x: CSCMMatrix, /, *, order: str = "K", to_cpu_memory: bool = False) -> np.ndarray:
            del to_cpu_memory
            return x.toarray(order="F" if order == "F" else "C")

    if CSCMMatrix not in generic_op.registry:

        @generic_op.register(CSCMMatrix)
        def _generic_op_cscm(
            x: CSCMMatrix,
            /,
            op: str,
            *,
            axis: int | None = None,
            dtype: Any = None,
            keep_cupy_as_array: bool = False,
        ):
            del keep_cupy_as_array
            return getattr(x, op)(axis=axis, **_dtype_kw(dtype, op))  # type: ignore[arg-type]

    if CSCMMatrix not in is_constant_.registry:

        @is_constant_.register(CSCMMatrix)
        def _is_constant_cscm(a: CSCMMatrix, /, *, axis: int | None = None):
            if axis is None:
                return bool(a.shape[0] == 0 or a.shape[1] == 0 or a.max() == a.min())
            if a.shape[axis] <= 1:
                return np.ones(a.shape[1 - axis], dtype=np.bool_)
            return a.max(axis=axis) == a.min(axis=axis)

    if CSCMMatrix not in _power.registry:

        @_power.register(CSCMMatrix)
        def _power_cscm(x: CSCMMatrix, n: int, /, dtype: Any = None) -> CSCMMatrix:
            return x.power(n, dtype=dtype)

    _REGISTERED.add("fast_array_utils")
    return True


def register_anndata() -> bool:
    """Register `CSCMMatrix` views, indexing, equality, and `IOSpec('cscm_matrix', '1.0.0')` with `anndata`."""
    if "anndata" in _REGISTERED:
        return True
    if not find_spec("anndata"):
        return False

    import anndata._core.index as _ad_index
    import h5py
    import zarr
    from anndata._core.merge import equal
    from anndata._core.views import _ViewMixin, as_view
    from anndata._io.specs.registry import _REGISTRY, IOSpec
    from anndata.utils import asarray, to_df

    _ensure_numpy_idx = getattr(_ad_index, "_ensure_numpy_idx", lambda fn: fn)
    _sub_disp = getattr(_ad_index, "_subset_dispatch", getattr(_ad_index, "_subset", None))

    spec = IOSpec(ENCODING_TYPE, ENCODING_VERSION)

    if CSCMMatrix not in as_view.registry:

        class CSCMMatrixView(_ViewMixin, CSCMMatrix):
            pass

        @as_view.register(CSCMMatrix)
        def _as_view_cscm(mtx: CSCMMatrix, view_args):
            return CSCMMatrixView(mtx, view_args=view_args)
    else:
        CSCMMatrixView = type(as_view(CSCMMatrix(np.zeros((1, 1), dtype=np.uint32)), None))  # type: ignore[assignment]

    try:
        import anndata.typing as _ad_typing

        _adt = getattr(_ad_typing, "_ArrayDataStructureTypes", None)
        if _adt is not None and "CSCMMatrix" not in str(_adt):
            _ad_typing._ArrayDataStructureTypes = _adt | CSCMMatrix  # type: ignore[attr-defined]
    except Exception:
        pass

    if _sub_disp is not None and hasattr(_sub_disp, "registry") and CSCMMatrix not in _sub_disp.registry:

        @_sub_disp.register(CSCMMatrix)
        @_ensure_numpy_idx
        def _subset_cscm(a: CSCMMatrix, subset_idx):
            if len(subset_idx) == 1:
                return a[subset_idx[0]]
            rows, cols = subset_idx
            if isinstance(rows, slice) and rows == slice(None):
                return a[:, cols]
            if isinstance(cols, slice) and cols == slice(None):
                return a[rows, :]
            return a[rows, :][:, cols]

    if CSCMMatrix not in equal.registry:

        @equal.register(CSCMMatrix)
        def _equal_cscm(a: CSCMMatrix, b) -> bool:
            if a.shape != getattr(b, "shape", None):
                return False
            if not a.has_offset and (not isinstance(b, CSCMMatrix) or not b.has_offset):
                return bool(equal(a.tocsr(), b.tocsr() if isinstance(b, CSCMMatrix) else b))
            return bool(np.array_equal(a.toarray(), asarray(b), equal_nan=True))

    if CSCMMatrix not in asarray.registry:

        @asarray.register(CSCMMatrix)
        def _asarray_cscm(x: CSCMMatrix) -> np.ndarray:
            return x.toarray()

    if CSCMMatrix not in to_df.registry:

        @to_df.register(CSCMMatrix)
        def _to_df_cscm(obj: CSCMMatrix, index=None, columns=None):
            import pandas as pd

            if obj.has_offset:
                return pd.DataFrame(obj.toarray(), index=index, columns=columns)
            return to_df(obj.tocsr(), index=index, columns=columns)

    try:
        _REGISTRY.get_writer(h5py.Group, CSCMMatrix)
    except Exception:

        @_REGISTRY.register_write(h5py.Group, CSCMMatrix, spec)
        @_REGISTRY.register_write(zarr.Group, CSCMMatrix, spec)
        @_REGISTRY.register_write(h5py.Group, CSCMMatrixView, spec)
        @_REGISTRY.register_write(zarr.Group, CSCMMatrixView, spec)
        def _write_cscm(f, k: str, v: CSCMMatrix, *, _writer, dataset_kwargs=MappingProxyType({})):
            del _writer, dataset_kwargs
            write_elem(f, k, v)

        @_REGISTRY.register_read(h5py.Group, spec)
        @_REGISTRY.register_read(zarr.Group, spec)
        def _read_cscm(elem, *, _reader) -> CSCMMatrix:
            del _reader
            return read_elem(elem)

        @_REGISTRY.register_read_partial(h5py.Group, spec)
        @_REGISTRY.register_read_partial(zarr.Group, spec)
        def _read_cscm_partial(elem, *, items=None, indices=(slice(None), slice(None))):
            del items
            idx = indices if isinstance(indices, tuple) else (indices, slice(None))
            rows = idx[0] if len(idx) >= 1 else slice(None)
            cols = idx[1] if len(idx) >= 2 else slice(None)
            if bool(elem.attrs.get("transposed", False)):
                mat = read_elem(elem)
                return mat[rows, cols]
            scalar_row = isinstance(rows, int | np.integer) and not isinstance(rows, bool)
            row_sel = [int(rows)] if scalar_row else rows
            sub = read_rows(elem, row_sel, elem_path="")
            if scalar_row:
                return sub[0, cols]
            if not (isinstance(cols, slice) and cols == slice(None)):
                sub = sub[:, cols]
                return sub.copy() if isinstance(sub, CSCMMatrix) else sub
            return sub

    _REGISTERED.add("anndata")
    return True


def register_scanpy() -> bool:
    """Register `CSCMMatrix` with Scanpy's `@singledispatch` preprocessing & aggregation functions."""
    if "scanpy" in _REGISTERED:
        return True
    if not find_spec("scanpy"):
        return False

    from operator import mul, truediv

    from scanpy._utils import _check_op, axis_mul_or_truediv, axis_nnz, check_nonnegative_integers
    from scanpy.get._aggregated import _aggregate
    from scanpy.preprocessing._highly_variable_genes import clip_square_sum
    from scanpy.preprocessing._qc import check_ns, top_segment_proportions
    from scanpy.preprocessing._simple import log1p

    if CSCMMatrix not in axis_mul_or_truediv.registry:

        @axis_mul_or_truediv.register(CSCMMatrix)
        def _axis_mul_div_cscm(
            x: CSCMMatrix,
            /,
            scaling_array: np.ndarray,
            axis: int,
            op,
            *,
            allow_divide_by_zero: bool = True,
            out: CSCMMatrix | None = None,
        ) -> CSCMMatrix:
            _check_op(op)
            if out is not None and out is not x:
                raise ValueError("`out` must be None or identical to `x`.")
            s = np.ravel(np.asarray(scaling_array))
            if not allow_divide_by_zero and op is truediv:
                s = np.where(s == 0, 1, s)
            bcast = s[None, :] if axis else s[:, None]
            res = (x * bcast) if op is mul else (x / bcast)
            return x._assign_from(res) if out is not None else res

    if CSCMMatrix not in axis_nnz.registry:

        @axis_nnz.register(CSCMMatrix)
        def _axis_nnz_cscm(x: CSCMMatrix, /, axis: int) -> np.ndarray:
            return x.axis_nnz(axis=axis)

    if CSCMMatrix not in check_nonnegative_integers.registry:

        @check_nonnegative_integers.register(CSCMMatrix)
        def _check_nonneg_int_cscm(x: CSCMMatrix, /) -> bool:
            return x.is_nonnegative_integer()

    if CSCMMatrix not in clip_square_sum.registry:

        @clip_square_sum.register(CSCMMatrix)
        def _clip_sq_cscm(data_batch: CSCMMatrix, clip_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            groups = np.zeros(data_batch.shape[0], dtype=np.int32)
            res = data_batch.group_reduce(groups, 1, clip=clip_val[None, :], sum=True, sumsq=True)
            return res["sumsq"][0], res["sum"][0]

    if CSCMMatrix not in top_segment_proportions.registry:

        @top_segment_proportions.register(CSCMMatrix)
        @check_ns
        def _top_seg_cscm(mtx: CSCMMatrix, ns) -> np.ndarray:
            ns_sorted = np.sort(np.asarray(list(ns), dtype=np.int64))
            with np.errstate(divide="ignore", invalid="ignore"):
                return mtx.row_topn_sums(ns_sorted) / mtx.sum(axis=1, dtype=np.float64)[:, None]

    if CSCMMatrix not in log1p.registry:

        @log1p.register(CSCMMatrix)
        def _log1p_cscm(x: CSCMMatrix, *, base: float | None = None, copy: bool = False) -> CSCMMatrix:
            out = None if copy else x
            x_log = np.log1p(x, out=out)
            return x_log if base is None else np.divide(x_log, np.log(base), out=out)

    if CSCMMatrix not in _aggregate.registry:
        import numpy as _np

        _aggregate.register(CSCMMatrix)(_aggregate.dispatch(_np.ndarray))

    _REGISTERED.add("scanpy")
    return True


def register_all() -> dict[str, bool]:
    """Register `CSCMMatrix` with all installed Scverse packages (`fast_array_utils`, `anndata`, `scanpy`)."""
    return {
        "fast_array_utils": register_fast_array_utils(),
        "anndata": register_anndata(),
        "scanpy": register_scanpy(),
    }


__all__ = [
    "register_fast_array_utils",
    "register_anndata",
    "register_scanpy",
    "register_all",
]
