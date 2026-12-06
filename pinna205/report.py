"""Shared pieces of the analysis scripts (scripts/analysis): readers of out-of-fold files, the statistics of a
system, paired comparisons, the choice of a resampling policy on the training folds, and the record of inputs
that every result file carries.

Every number of the paper comes from a result file written by one of these scripts; a result file names the
script, its command line, and every input file with its SHA-256. Paths are recorded relative to RUNS_DIR or to
the P205 home, never as the absolute path of a machine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import contours, folds, io, metric, provenance
from .config import HOME, RUNS_DIR
from .earset import EarSet
from .schema import SCHEMA


def rel_path(path) -> str:
    """`path` relative to RUNS_DIR or to the P205 home (links followed if needed), else its name."""
    path = Path(path)
    for p, base in ((path, RUNS_DIR), (path.resolve(), RUNS_DIR.resolve()), (path, HOME),
                    (path.resolve(), HOME.resolve())):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return path.name


def input_record(paths: dict) -> dict:
    """{label: {"path": relative path, "sha256": hash}} of the input files of a result."""
    return {k: {"path": rel_path(p), "sha256": provenance.file_hash(p)} for k, p in paths.items()}


def command_line() -> str:
    """The command that ran, with every absolute path made relative (never a machine path in a result file)."""
    words = [Path(sys.argv[0]).name]
    for w in sys.argv[1:]:
        words.append(rel_path(w) if w.startswith(("/", "~")) or Path(w).exists() else w)
    return " ".join(words)


def provenance_record(script: str, inputs: dict, **notes) -> dict:
    return {"script": script, "command": command_line(), "inputs": input_record(inputs),
            "code": provenance.code_version(), "time": provenance.now(), **notes}


def rounded(x, digits: int = 4):
    """`x` with every float rounded to `digits` decimals (0.1 um at 4), for compact result files."""
    if isinstance(x, dict):
        return {str(k): rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), digits)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return rounded(x.tolist(), digits)
    return x


def write_json(path, doc: dict, digits: int = 4) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rounded(doc, digits), indent=1) + "\n")


def benchmark_labels(names=None) -> tuple[list[str], np.ndarray]:
    """(ears, labels) of the benchmark in the canonical frame, from the ear cache."""
    es = EarSet(ears=names)
    return list(es.names), es.landmarks()


def load_oof(path, names) -> np.ndarray:
    """Out-of-fold points (n, n_landmarks, 3) of `names`, in that order; every ear must be predicted by the
    model of its own fold."""
    d = io.load_preds(path)
    if np.any(np.asarray(d["fold"]) < 0):
        raise ValueError(f"{path}: predictions of a model trained on all ears are not out-of-fold")
    by_name = dict(zip(d["names"], d["points"]))
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"{path}: {len(missing)} ears missing (first {missing[0]})")
    return np.stack([by_name[n] for n in names])


def load_group_oof(group_dir, names) -> np.ndarray:
    """Out-of-fold points of a view group of the image line, merged over its per-fold files."""
    files = sorted(Path(group_dir).glob("oof_f*.npz"))
    if not files:
        raise FileNotFoundError(f"no oof_f*.npz in {group_dir}")
    by_name = {}
    for f in files:
        d = io.load_preds(f)
        by_name.update(zip(d["names"], d["points"]))
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"{group_dir}: {len(missing)} ears missing (first {missing[0]})")
    return np.stack([by_name[n] for n in names])


def per_contour_split(X, G) -> dict:
    """Per contour: mean error, along, across (mm) and the along share of the squared error."""
    d = metric.distances(X, G)
    along, across = metric.along_across(X, G)
    T = SCHEMA.tangents(G)
    a2 = np.sum((np.asarray(X, float) - np.asarray(G, float)) * T, axis=-1) ** 2
    out = {}
    for c in SCHEMA.contours:
        s = slice(c.start, c.stop)
        out[c.name] = {"mean_mm": float(d[..., s].mean()), "along_mm": float(along[..., s].mean()),
                       "across_mm": float(across[..., s].mean()),
                       "along_share_of_squared_error": float(a2[..., s].sum() / (d[..., s] ** 2).sum())}
    return out


def system_stats(X, G, names) -> dict:
    """metric.summarize plus the per-contour split and the per-landmark means."""
    s = metric.summarize(X, G, names)
    s["ci95_mm"] = list(s["ci95_mm"])
    s["fold_range_mm"] = list(s["fold_range_mm"])
    f = np.array([folds.fold_of_ear(n) for n in names])
    e = metric.ear_errors(X, G)
    s["fold_means_mm"] = {str(k): float(e[f == k].mean()) for k in sorted(set(f.tolist()))}
    s["contours"] = per_contour_split(X, G)
    along, across = metric.along_across(X, G)
    s["per_landmark_mm"] = metric.distances(X, G).mean(axis=0).tolist()
    s["per_landmark_along_mm"] = along.mean(axis=0).tolist()
    s["per_landmark_across_mm"] = across.mean(axis=0).tolist()
    _, subj = metric.subject_means(e, names)
    s["subject_quartiles_mm"] = [float(v) for v in np.percentile(subj, [25, 50, 75])]
    return s


def paired_report(base_err, new_err, names, base: str = "", new: str = "") -> dict:
    """metric.paired (new minus base, on subjects) with the two means and the half width of the 95 % interval."""
    p = metric.paired(base_err, new_err, names)
    p["ci95_mm"], p["ci90_mm"] = list(p["ci95_mm"]), list(p["ci90_mm"])
    p["half_width95_mm"] = float((p["ci95_mm"][1] - p["ci95_mm"][0]) / 2)
    p["base"], p["new"] = base, new
    p["base_mean_mm"], p["new_mean_mm"] = float(np.mean(base_err)), float(np.mean(new_err))
    return p


def choose_policy_per_fold(errors_by_policy: dict, names) -> dict:
    """For every fold, the policy with the lowest mean error over the ears of the other folds (the registered
    choice of a resampling policy, experiments/REGISTRY.md); `errors_by_policy` maps a policy to per-ear errors."""
    f = np.array([folds.fold_of_ear(n) for n in names])
    out = {}
    for k in sorted(set(f.tolist())):
        scores = {p: float(np.asarray(e)[f != k].mean()) for p, e in errors_by_policy.items()}
        out[int(k)] = {"policy": min(scores, key=scores.get), "scores_mm": scores}
    return out


def assemble_by_policy(points_by_policy: dict, choice: dict, names) -> np.ndarray:
    """Points of every ear taken from the policy chosen for its fold."""
    f = np.array([folds.fold_of_ear(n) for n in names])
    first = next(iter(points_by_policy.values()))
    out = np.full(np.shape(first), np.nan)
    for k, c in choice.items():
        out[f == int(k)] = np.asarray(points_by_policy[c["policy"]])[f == int(k)]
    return out


def refine_by_policy(X, names, meshes, policies=contours.POLICIES) -> dict:
    """{policy: refined points} of raw predictions X (n, n_landmarks, 3): resampled by the policy, whose learned
    positions come from the training labels of the ear's fold (inside the fold guard), and snapped onto the
    surface; `meshes(ear)` returns the mesh of an ear."""
    from .deep.data import fit_resampler
    f = np.array([folds.fold_of_ear(n) for n in names])
    out = {p: np.empty_like(np.asarray(X, float)) for p in policies}
    for k in sorted(set(f.tolist())):
        train = [n for n, fk in zip(names, f) if fk != k]
        resamplers = {}
        with folds.guard(k):
            for p in policies:
                resamplers[p] = fit_resampler(p, train)
        for i in np.flatnonzero(f == k):
            mesh = meshes(names[i])
            for p in policies:
                out[p][i] = contours.refine(X[i], mesh, resamplers[p])
    return out
