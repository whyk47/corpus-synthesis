"""Runtime configuration, read from environment variables at import time.

Every path defaults to a location under the workspace directory, which is the
current working directory unless ``CORPUS_SYNTHESIS_HOME`` is set. Nothing is
created on import.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Sequence


def _path(var: str, default: Path) -> Path:
    value = os.environ.get(var, "").strip()
    return Path(value).expanduser() if value else default


HOME = _path("CORPUS_SYNTHESIS_HOME", Path.cwd()).resolve()
DB_PATH = _path("CORPUS_SYNTHESIS_DB", HOME / "corpus_synthesis.db")
EXTRACTIONS_DIR = _path("CORPUS_SYNTHESIS_EXTRACTIONS_DIR", HOME / "extractions")
CORPUS_DIR = _path("CORPUS_SYNTHESIS_CORPUS_DIR", HOME / "corpus")
CORPUS_DB = CORPUS_DIR / "corpus.db"
DOWNLOADS_DIR = CORPUS_DIR / "downloads"
TASKS_DIR = HOME / "scratchpad" / "subagent_tasks"

#: Directory holding external library-database adapters. They are not part of
#: this repository. Unset by default.
ADAPTERS_DIR = os.environ.get("CORPUS_SYNTHESIS_ADAPTERS_DIR", "").strip()


def enable_adapters() -> None:
    """Make the external adapter directory importable, if one is configured."""
    if ADAPTERS_DIR and ADAPTERS_DIR not in sys.path:
        # Appended, not prepended, so adapters cannot shadow installed packages.
        sys.path.append(ADAPTERS_DIR)


def require_adapters(names: Sequence[str]) -> None:
    """Exit with a clear message if a required external adapter is missing."""
    enable_adapters()
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise SystemExit(
            "This script needs external adapter modules that are not part of this "
            f"repository: {', '.join(missing)}. Set CORPUS_SYNTHESIS_ADAPTERS_DIR "
            "to a directory that provides them. See scripts/README.md."
        )
