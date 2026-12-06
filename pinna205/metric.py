"""Error measures of the benchmark and their statistics, as registered in experiments/REGISTRY.md.

Error: Euclidean distance in mm, averaged over the landmarks and the ears; also per contour, and split into the
component along the contour and the remainder, with the tangents of the true contour. The unit of inference is
the subject (mean of its two ears); intervals come from a subject bootstrap with 10,000 resamples, seed 0,
percentile. Two systems are compared paired on subjects.
"""
from __future__ import annotations

import numpy as np

from . import folds
from .schema import SCHEMA

N_BOOT = 10_000
SEED = 0


def distances(preds, gts) -> np.ndarray:
    """Per-landmark Euclidean distances, shape (..., n_landmarks)."""
    preds, gts = np.asarray(preds, float), np.asarray(gts, float)
    if preds.shape != gts.shape or preds.shape[-2:] != (SCHEMA.n_landmarks, 3):
        raise ValueError(f"shapes {preds.shape} and {gts.shape}")
    return np.linalg.norm(preds - gts, axis=-1)


def ear_errors(preds, gts) -> np.ndarray:
    """Mean distance of every ear, (n,)."""
    return distances(preds, gts).mean(axis=-1)


def per_contour(preds, gts) -> dict[str, float]:
    d = distances(preds, gts)
    return {c.name: float(d[..., c.start:c.stop].mean()) for c in SCHEMA.contours}


def along_across(preds, gts) -> tuple[np.ndarray, np.ndarray]:
    """|component along the true contour| and |remainder| of every error vector, each (..., n_landmarks)."""
    d = np.asarray(preds, float) - np.asarray(gts, float)
    T = SCHEMA.tangents(gts)
    a = np.sum(d * T, axis=-1)
    return np.abs(a), np.linalg.norm(d - a[..., None] * T, axis=-1)


def subject_means(values, ears) -> tuple[list[str], np.ndarray]:
    """Mean of a per-ear quantity over the ears of each subject, subjects sorted by number."""
    values = np.asarray(values, float)
    subj = [e.rsplit("_", 1)[0] for e in ears]
    names = sorted(set(subj), key=lambda s: int(s[2:]))
    return names, np.array([values[[i for i, s in enumerate(subj) if s == n]].mean() for n in names])


def bootstrap(values, level: float = 0.95, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Percentile interval of the mean of `values` (one value per subject)."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def summarize(preds, gts, ears) -> dict:
    """Headline statistics of a set of predictions (ears in any order, both ears of every subject)."""
    e = ear_errors(preds, gts)
    subjects, s = subject_means(e, ears)
    along, across = along_across(preds, gts)
    d2 = distances(preds, gts) ** 2
    T = SCHEMA.tangents(gts)
    a2 = np.sum((np.asarray(preds, float) - np.asarray(gts, float)) * T, axis=-1) ** 2
    f = np.array([folds.fold_of_ear(x) for x in ears])
    by_fold = [float(e[f == k].mean()) for k in sorted(set(f))]
    return {"ears": len(e), "subjects": len(subjects), "mean_mm": float(e.mean()),
            "ci95_mm": bootstrap(s), "median_subject_mm": float(np.median(s)),
            "p90_subject_mm": float(np.percentile(s, 90)), "worst_subject_mm": float(s.max()),
            "worst_subject": subjects[int(np.argmax(s))],
            "fold_range_mm": (min(by_fold), max(by_fold)), "per_contour_mm": per_contour(preds, gts),
            "along_mm": float(along.mean()), "across_mm": float(across.mean()),
            "along_share_of_squared_error": float(a2.sum() / d2.sum())}


def paired(base, new, ears) -> dict:
    """Comparison of two systems on the same ears; `base` and `new` are per-ear errors.

    Differences are new minus base per subject (negative: the new system is better). `adopt` applies the
    registered adoption rule: at least four of five folds improve and the 90 % interval excludes zero.
    """
    subjects, b = subject_means(base, ears)
    _, n = subject_means(new, ears)
    d = n - b
    fold_of = np.array([folds.fold_of_subject(s) for s in subjects])
    folds_improved = int(sum(d[fold_of == k].mean() < 0 for k in sorted(set(fold_of))))
    ci90 = bootstrap(d, 0.90)
    return {"subjects": len(d), "mean_diff_mm": float(d.mean()), "ci95_mm": bootstrap(d), "ci90_mm": ci90,
            "relative": float(d.mean() / b.mean()), "subjects_improved": int((d < 0).sum()),
            "folds_improved": folds_improved, "folds": len(set(fold_of)),
            "adopt": bool(folds_improved >= 4 and ci90[1] < 0)}
