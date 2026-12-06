"""Paths of data, caches, runs and trained models.

Data, caches, runs and trained models live outside the repository, by default under ~/p205. P205_HOME moves
all four; P205_DATA, P205_CACHE, P205_RUNS and P205_MODEL move them one at a time. A directory that holds a
file named `.p205_forbidden` is refused together with everything below it; the marker is placed at the root of
any tree whose content this project must not read or write.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER = ".p205_forbidden"
SIDES = ("left", "right")


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def check_path(path) -> Path:
    """`path` resolved, after checking that no directory on the way up holds the marker."""
    p = Path(path).expanduser().resolve()
    for d in (p, *p.parents):
        if (d / MARKER).exists():
            raise RuntimeError(f"{p} lies in a tree marked with {MARKER} at {d}; "
                               "data, caches and runs must live elsewhere")
    return p


HOME = _env_path("P205_HOME", Path("~/p205").expanduser())
DATA_ROOT = check_path(_env_path("P205_DATA", HOME / "data"))
CACHE_DIR = check_path(_env_path("P205_CACHE", HOME / "cache"))
RUNS_DIR = check_path(_env_path("P205_RUNS", HOME / "runs"))
MODEL_DIR = check_path(_env_path("P205_MODEL", HOME / "model"))     # bundles of the delivered estimator
RAW_DIR = DATA_ROOT / "raw"
DERIVED_DIR = DATA_ROOT / "derived"
# the MATLAB code of Fantini et al. at its pinned commit, downloaded by scripts/data/00_download.py
FANTINI_CODE_DIR = RAW_DIR / "pinna-anthropometry-extraction"
