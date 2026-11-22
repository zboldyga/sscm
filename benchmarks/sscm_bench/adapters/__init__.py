"""Registry and factory for all 13 benchmarked system variants (`sscm`, `csr`, `csc`, `bpcells`)."""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass

from .base import SystemAdapter, UnsupportedOperationError
from .bpcells import BPCellsAdapter, probe_bpcells_runtime
from .sscm_adapter import SSCMH5ADAdapter, SSCMZarrAdapter
from .scipy_adapter import (
    CSCH5ADAdapter,
    CSCMemAdapter,
    CSCZarrAdapter,
    CSRGatherAdapter,
    CSRH5ADAdapter,
    CSRMemAdapter,
    CSRZarrAdapter,
)


@dataclass(frozen=True)
class SystemSpec:
    name: str
    family: str
    description: str


SYSTEM_SPECS: tuple[SystemSpec, ...] = (
    SystemSpec("sscm-h5ad", "sscm", "AnnData in .h5ad with SSCMMatrix (IOSpec 'sscm_matrix', 1x Store deduplicated)"),
    SystemSpec("sscm-zarr", "sscm", "AnnData in .zarr with SSCMMatrix (IOSpec 'sscm_matrix', 1x Store deduplicated)"),
    SystemSpec("csr-mem", "csr", "In-memory AnnData (sp.csr_matrix) + Scanpy + fast-array-utils + illico (yardstick)"),
    SystemSpec("csr-gather", "csr", "Companion baseline on batch.* & subset.* using compiled C11 pthread CSR gather"),
    SystemSpec("csr-h5ad", "csr", "Uncompressed .h5ad CSR (ad.read_h5ad + backed='r' partial reads)"),
    SystemSpec("csr-zarr", "csr", "Uncompressed .zarr CSR (ad.read_zarr + Zarr SparseDataset partial reads)"),
    SystemSpec("csc-mem", "csc", "In-memory AnnData (sp.csc_matrix, pre-allocated CSR->CSC chunk scatter)"),
    SystemSpec("csc-h5ad", "csc", "Uncompressed .h5ad CSC (ad.read_h5ad + backed='r' partial reads)"),
    SystemSpec("csc-zarr", "csc", "Uncompressed .zarr CSC (ad.read_zarr + Zarr SparseDataset partial reads)"),
    SystemSpec("bpcells-cell", "bpcells", "BPCells native directory (write_matrix_dir, cell-major) via Rscript bridge"),
    SystemSpec("bpcells-feature", "bpcells", "BPCells native directory (transpose_storage_order, feature-major) via Rscript"),
    SystemSpec("bpcells-cell-h5", "bpcells", "BPCells HDF5 (write_matrix_hdf5, cell-major) via Rscript bridge"),
    SystemSpec("bpcells-feature-h5", "bpcells", "BPCells HDF5 (write_matrix_hdf5, feature-major) via Rscript bridge"),
)

ALL_SYSTEM_NAMES: tuple[str, ...] = tuple(s.name for s in SYSTEM_SPECS)

_PYTHON_ADAPTER_CLASSES: dict[str, type[SystemAdapter]] = {
    "sscm-h5ad": SSCMH5ADAdapter,
    "sscm-zarr": SSCMZarrAdapter,
    "csr-mem": CSRMemAdapter,
    "csr-gather": CSRGatherAdapter,
    "csr-h5ad": CSRH5ADAdapter,
    "csr-zarr": CSRZarrAdapter,
    "csc-mem": CSCMemAdapter,
    "csc-h5ad": CSCH5ADAdapter,
    "csc-zarr": CSCZarrAdapter,
}


def create_adapter(name: str) -> SystemAdapter:
    """Instantiate a `SystemAdapter` by canonical name."""
    if name in _PYTHON_ADAPTER_CLASSES:
        return _PYTHON_ADAPTER_CLASSES[name]()
    if name in ("bpcells-cell", "bpcells-feature", "bpcells-cell-h5", "bpcells-feature-h5"):
        return BPCellsAdapter(name)  # type: ignore[arg-type]
    raise KeyError(f"Unknown system {name!r}. Valid systems: {', '.join(ALL_SYSTEM_NAMES)}")


def probe_all_systems() -> list[dict[str, object]]:
    """Return availability status and description for every registered system adapter on this machine."""
    bp_ok, bp_msg = probe_bpcells_runtime()
    rows: list[dict[str, object]] = []
    for spec in SYSTEM_SPECS:
        if spec.family == "bpcells":
            ok, status = bp_ok, bp_msg
        else:
            ok, status = _PYTHON_ADAPTER_CLASSES[spec.name].is_available()
        rows.append(
            {
                "name": spec.name,
                "family": spec.family,
                "available": ok,
                "status": status,
                "description": spec.description,
            }
        )
    return rows


def resolve_systems(patterns: str | Sequence[str] | None) -> list[str]:
    """Resolve comma/glob system patterns (e.g. `'sscm-*,csr-mem'`) into canonical system names."""
    if patterns is None:
        return list(ALL_SYSTEM_NAMES)
    toks = [t.strip() for p in ([patterns] if isinstance(patterns, str) else patterns) for t in str(p).split(",") if t.strip()]
    if not toks or toks == ["all"]:
        return list(ALL_SYSTEM_NAMES)
    out: list[str] = []
    for pat in toks:
        matched = [s for s in ALL_SYSTEM_NAMES if fnmatch.fnmatchcase(s, pat)]
        if not matched:
            raise ValueError(f"System pattern {pat!r} matched 0 systems. Valid: {', '.join(ALL_SYSTEM_NAMES)}")
        for m in matched:
            if m not in out:
                out.append(m)
    return out


__all__ = [
    "ALL_SYSTEM_NAMES",
    "BPCellsAdapter",
    "SYSTEM_SPECS",
    "SystemAdapter",
    "SystemSpec",
    "UnsupportedOperationError",
    "create_adapter",
    "probe_all_systems",
    "resolve_systems",
]
