#!/usr/bin/env python3
"""Thin standalone CLI wrapper for `cscm_bench` (`python benchmarks/run_benchmark.py ...`)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def _bootstrap_env() -> None:
    here = Path(__file__).resolve().parent
    repo_src = here.parent / "src"
    for p in (str(here), str(repo_src)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    # Ensure Matplotlib (imported transitively by Scanpy) has a fast writable config dir.
    if "MPLCONFIGDIR" not in os.environ:
        default_mpl = Path.home() / ".matplotlib"
        if not os.access(default_mpl if default_mpl.exists() else Path.home(), os.W_OK):
            uid = getattr(os, "getuid", lambda: 0)()
            mpl_dir = Path(tempfile.gettempdir()) / f"cscm_bench_mpl_{uid}"
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)


if __name__ == "__main__":
    _bootstrap_env()
    from cscm_bench.cli import main

    raise SystemExit(main())
