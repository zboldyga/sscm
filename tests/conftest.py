from __future__ import annotations

import os
from pathlib import Path
import sys

_TESTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _TESTS_DIR.parent
_SRC_DIR = _ROOT_DIR / "src"
try:
    import sscm as _installed_sscm  # noqa: F401
except ImportError:
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

os.environ.setdefault("SSCM_EMU_H", str(_TESTS_DIR / "emu.h"))
if sys.platform == "darwin":
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
