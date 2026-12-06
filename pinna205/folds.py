"""Subject-level folds of the benchmark (folds/subject_folds.json), and the guard that keeps the labels of a
held-out fold out of the statistics estimated for it."""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from .config import REPO_ROOT
from .schema import SCHEMA

FOLDS_FILE = REPO_ROOT / "folds" / "subject_folds.json"


@lru_cache(maxsize=1)
def _doc() -> dict:
    doc = json.loads(FOLDS_FILE.read_text())
    if doc["schema"] != SCHEMA.name:
        raise ValueError(f"{FOLDS_FILE} is for schema {doc['schema']}, not {SCHEMA.name}")
    return doc


def n_folds() -> int:
    return int(_doc()["n_folds"])


def subjects() -> list[str]:
    return sorted(_doc()["subjects"], key=lambda s: int(s[2:]))


def ears() -> list[str]:
    return [f"{s}_{side}" for s in subjects() for side in ("left", "right")]


def fold_of_subject(subject: str) -> int:
    return int(_doc()["subjects"][subject])


def fold_of_ear(ear: str) -> int:
    return fold_of_subject(ear.rsplit("_", 1)[0])


def split(fold: int) -> tuple[list[str], list[str]]:
    """(training ears, test ears) of one fold."""
    train = [e for e in ears() if fold_of_ear(e) != fold]
    test = [e for e in ears() if fold_of_ear(e) == fold]
    return train, test


def training_subset(train: list[str], frac: float, seed: int) -> list[str]:
    """The ears of a share of the subjects of `train`, for learning curves; both ears of a subject go together.

    The subjects, sorted by number, are permuted with default_rng(seed) and the first round(frac * n) are kept,
    so for one seed the subsets of increasing shares are nested, and every line of the estimator trained with
    the same (frac, seed) on the same fold sees the same subjects.
    """
    if frac >= 1.0:
        return list(train)
    subjects = sorted({e.rsplit("_", 1)[0] for e in train}, key=lambda s: int(s[2:]))
    keep = set(np.random.default_rng(seed).permutation(subjects)[:max(1, round(frac * len(subjects)))].tolist())
    return [e for e in train if e.rsplit("_", 1)[0] in keep]


class FoldLeak(RuntimeError):
    """A label of the held-out fold was read while statistics of that fold were being estimated."""


_GUARDS: list["Guard"] = []


class Guard:
    def __init__(self, fold: int) -> None:
        if not 0 <= fold < n_folds():
            raise ValueError(f"no fold {fold}")
        self.fold = fold
        self.touched: set[str] = set()


@contextmanager
def guard(fold: int | None):
    """Context in which reading the label of an ear of `fold` raises FoldLeak.

    Everything estimated from data for a fold (shape model, template, weights, thresholds, ...) is built inside
    this context; the loaders of labels call `label_access`. The guard records the ears whose labels were read.
    `fold=None`, for a model estimated from all ears, guards nothing and yields None.
    """
    if fold is None:
        yield None
        return
    g = Guard(fold)
    _GUARDS.append(g)
    try:
        yield g
    finally:
        _GUARDS.remove(g)


def label_access(ear: str) -> None:
    """Called by every reader of labels."""
    for g in _GUARDS:
        if fold_of_ear(ear) == g.fold:
            raise FoldLeak(f"label of {ear} (fold {g.fold}) read while estimating fold {g.fold}")
        g.touched.add(ear)
