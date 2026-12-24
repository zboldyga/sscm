"""Public value types for `sscm`."""

from __future__ import annotations

from typing import Any, NamedTuple


class TokenBatch(NamedTuple):
    """Jagged padded token batch `(col_ids, values, lengths)` (`-1` / `0.0` pad)."""

    col_ids: Any
    values: Any
    lengths: Any


TokenBatch.__module__ = "sscm"

__all__ = ["TokenBatch"]
