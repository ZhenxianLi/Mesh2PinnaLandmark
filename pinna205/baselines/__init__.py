"""Baselines of the benchmark, run under the protocol of the method.

Every baseline uses the folds of `pinna205.folds`, estimates everything it learns for a fold inside the guard of
that fold from the training ears only, post-processes its points like every other system (snap onto the ear
surface, resample the contours with a `contours.Resampler`) and writes out-of-fold predictions in the canonical
frame with `io.save_preds`. The helpers here hold that common part; the baselines are

  pointnet  PointNet++-style regression from the cropped ear (after O'Sullivan and Zafeiriou 2020)
  asm       active shape model on lateral depth images (after Cootes et al. 1995)

A run writes RUNS_DIR/baselines/<baseline>/<tag>/folds/fold<k>.npz and .json, one per fold, and merges the folds
present into oof.npz and results.json after every fold, so that folds run in separate processes add up. The
merged files are replaced atomically; merging once more after the last process ends (`--collect` of the
scripts) settles any race between processes that finish together.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .. import contours, earset, folds, io, metric, provenance
from ..config import RUNS_DIR


def run_dir(baseline: str, tag: str) -> Path:
    return RUNS_DIR / "baselines" / baseline / tag


def parse_folds(arg: str) -> list[int]:
    """'all' or a comma-separated list of folds."""
    if arg == "all":
        return list(range(folds.n_folds()))
    out = sorted({int(x) for x in arg.split(",") if x.strip()})
    if not out or not all(0 <= k < folds.n_folds() for k in out):
        raise ValueError(f"bad folds {arg!r}")
    return out


def parse_limit(arg: str | None) -> tuple[int | None, int | None]:
    """'N' or 'N,M' (training ears, test ears), either may be 'all'; for smoke runs."""
    if not arg:
        return None, None
    parts = [p.strip() for p in arg.split(",")]
    if len(parts) == 1:
        parts *= 2
    n_train, n_test = (None if p in ("", "all") else int(p) for p in parts[:2])
    return n_train, n_test


def fold_split(fold: int, limit: tuple[int | None, int | None] = (None, None)) -> tuple[list[str], list[str]]:
    """(training ears, test ears) of a fold, cut to the first ears of each list when limited."""
    train, test = folds.split(fold)
    return train[:limit[0]], test[:limit[1]]


def canonical_labels(ears, cache_dir=earset.EAR_CACHE) -> np.ndarray:
    """Labels (n, n_landmarks, 3) of the ears in the canonical frame, from the ear cache.

    Every ear is reported to the fold guard before any file is opened, so asking for a held-out ear raises
    FoldLeak whether or not its data are present.
    """
    ears = list(ears)
    for e in ears:
        folds.label_access(e)
    return np.stack([earset.CachedEar(e, earset.cache_path(e, cache_dir)).landmarks for e in ears])


def postprocess(points, mesh, resampler: contours.Resampler) -> np.ndarray:
    """The post-processing of every system: resampling of the contours alternated with snapping onto the ear."""
    return contours.refine(points, mesh, resampler)


def save_fold(out: Path, fold: int, ears, points, info: dict, **arrays) -> None:
    """Predictions of one fold for its own test ears, and what the fold estimated (`info`)."""
    d = Path(out) / "folds"
    d.mkdir(parents=True, exist_ok=True)
    ears, arrays = list(ears), {k: np.asarray(v) for k, v in arrays.items()}
    _replace(d / f"fold{fold}.json", lambda p: p.write_text(json.dumps(info, indent=1, default=_plain) + "\n"))
    _replace(d / f"fold{fold}.npz",
             lambda p: io.save_preds(p, ears, points, fold=[fold] * len(ears), frame="canonical", **arrays))


def _replace(path: Path, write) -> None:
    """Write through a hidden temporary file and rename it, so that no reader sees a partial file."""
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def collect(out: Path, baseline: str, variants=(), extras=(), choose=()) -> dict:
    """Merge the folds written so far into oof.npz and results.json; returns the results.

    Every fold file carries the recipe of its run (`info["recipe"]`, and `info["limited"]` for a smoke run);
    folds run with different recipes are not merged. The labels of the test ears are read here, after every
    prediction was made and outside any guard. Each name in `variants` is an extra array of points of the fold
    files (e.g. the points before post-processing) that is summarised next to the predictions; `extras` are
    merged without a summary. With `choose`, a tuple of variants, the merged points of fold k are the variant
    with the lowest mean error over the ears of the other folds written so far (the first variant when no other
    fold is there yet), and the choice per fold is recorded.
    """
    out = Path(out)
    parts = sorted((out / "folds").glob("fold*.npz"), key=lambda p: int(p.stem[4:]))
    if not parts:
        raise FileNotFoundError(f"no fold predictions in {out / 'folds'}")
    infos = {p.stem: json.loads(p.with_suffix(".json").read_text()) for p in parts}
    recipe = next(iter(infos.values())).get("recipe")
    if any(i.get("recipe") != recipe for i in infos.values()):
        raise ValueError(f"the folds in {out} were run with different recipes; use one tag per recipe")
    limited = any(bool(i.get("limited")) for i in infos.values())
    loaded = [io.load_preds(p) for p in parts]
    order = {e: i for i, e in enumerate(folds.ears())}
    rows = sorted(((order[e], j, i) for j, d in enumerate(loaded) for i, e in enumerate(d["names"])))
    ears = [loaded[j]["names"][i] for _, j, i in rows]
    take = {k: np.stack([loaded[j][k][i] for _, j, i in rows]) for k in ("points", *variants, *extras)}
    fold = np.array([folds.fold_of_ear(e) for e in ears])
    gts = canonical_labels(ears)
    choice = {}
    if choose:
        err = {v: metric.ear_errors(take[v], gts) for v in choose}
        for k in sorted(set(fold.tolist())):
            others = fold != k
            choice[k] = min(choose, key=lambda v: err[v][others].mean()) if others.any() else choose[0]
            take["points"][fold == k] = take[choice[k]][fold == k]
    _replace(out / "oof.npz", lambda p: io.save_preds(p, ears, take["points"], fold=fold, frame="canonical",
                                                      **{k: take[k] for k in (*variants, *extras)}))
    per_ear = metric.ear_errors(take["points"], gts)
    done = sorted({int(f) for f in fold})
    results = {"baseline": baseline, "tag": out.name, "code": provenance.code_version(),
               "time": provenance.now(), "folds_done": done,
               "complete": len(done) == folds.n_folds() and not limited,
               "limited": limited, "recipe": recipe,
               "folds": {k: {n: v for n, v in info.items() if n not in ("recipe", "limited")}
                         for k, info in infos.items()},
               "summary": metric.summarize(take["points"], gts, ears),
               "choice_per_fold": {str(k): v for k, v in choice.items()},
               "per_ear_mm": {e: round(float(v), 4) for e, v in zip(ears, per_ear)}}
    for k in variants:
        results[f"summary_{k}"] = metric.summarize(take[k], gts, ears)
        errors = metric.ear_errors(take[k], gts)
        results[f"per_ear_{k}_mm"] = {e: round(float(v), 4) for e, v in zip(ears, errors)}
    _replace(out / "results.json", lambda p: p.write_text(json.dumps(results, indent=1, default=_plain) + "\n"))
    return results


def _plain(x):
    """JSON form of numpy values."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not serialisable: {type(x).__name__}")
