"""Baselines of stage A on the same folds: the mean shape, rigid templates, and two oracle ceilings.

    python scripts/baselines/ladder.py [--folds 0 1 2 3 4] [--pca 5 10 20 40 60 80] [--limit N] [--tag ladder]

Every statistic comes from the training ears of the fold, inside its guard, and the held-out ears are used
through their meshes only; the oracle rows read the held-out labels and are diagnostics, not methods.
  mean_shape        mean training label in the canonical frame; the only placement is the frame of the
                    heads (origin between the ear canals), so nothing of the held-out ear is used
  rigid_template    the template ear of the fold (build_correspondence.py), moved by rigid ICP of its surface
                    onto the crop, carrying its labels
  rigid_mean        the Procrustes mean of the registered training surfaces at the canonical pose, rigid ICP
                    onto the crop, landmarks read through the template: stage A without shape coefficients
  <row>_refined_<policy>  the same, resampled with the policy and snapped onto the crop (none: snapped only)
  oracle_rigid      Procrustes mean of the training labels, rigidly aligned to the true labels
  oracle_pca_<K>    true labels projected on the first K components of the training shape model
Writes RUNS_DIR/baselines/<tag>/results.json and an out-of-fold file (canonical frame) per non-oracle row.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from pinna205 import contours, folds, io, metric, nicp, pipeline, provenance, stage_a
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.shape import ShapeModel, align, generalized_procrustes, procrustes


def run_fold(fold: int, pca: list[int], limit: int | None):
    """Rows of the held-out ears of one fold: {row: (n_test, n_landmarks, 3)}."""
    train, test = folds.split(fold)
    if limit:
        train, test = train[:limit], test[:limit]
    rows: dict[str, list] = {}
    with folds.guard(fold):
        labels = EarSet(ears=train).landmarks()
        raw_mean = labels.mean(axis=0)
        model = ShapeModel.fit(labels, n_components=min(max(pca), len(labels) - 1))
        resamplers = {p: contours.Resampler.fit(p, labels) for p in contours.POLICIES}
        tpl = stage_a.load_template(fold)
        vertex_sets = stage_a.load_registrations(fold, train, tpl)
        _, mean_surface = generalized_procrustes(vertex_sets, iterations=stage_a.Recipe().gpa_iterations)
        canonical = procrustes(mean_surface, vertex_sets.mean(axis=0))
        mean_landmarks = tpl.transfer(mean_surface)
        test_ears = EarSet(ears=test)
        for ear in test_ears:
            mesh = ear.mesh
            base = {"mean_shape": raw_mean,
                    "rigid_template": nicp.rigid_icp(tpl.mesh.vertices, mesh).apply(tpl.landmarks),
                    "rigid_mean": pipeline.initial_pose(mean_surface, mesh, canonical).apply(mean_landmarks)}
            for name, X in base.items():
                rows.setdefault(name, []).append(X)
                for p, r in resamplers.items():
                    rows.setdefault(f"{name}_refined_{p}", []).append(contours.refine(X, mesh, r))
    for truth in test_ears.landmarks():
        rows.setdefault("oracle_rigid", []).append(align(model.mean, truth))
        for k in pca:
            if k <= model.n_components:
                rows.setdefault(f"oracle_pca_{k}", []).append(model.reconstruct(truth, n_components=k))
    return test, {name: np.stack(v) for name, v in rows.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(folds.n_folds())))
    ap.add_argument("--pca", type=int, nargs="+", default=[5, 10, 20, 40, 60, 80])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="ladder")
    a = ap.parse_args()
    out = RUNS_DIR / "baselines" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ears, fold_of, rows = [], [], {}
    for fold in a.folds:
        test, R = run_fold(fold, a.pca, a.limit)
        ears += test
        fold_of += [fold] * len(test)
        for name, P in R.items():
            rows.setdefault(name, []).append(P)
        print(f"fold {fold}: {len(test)} held-out ears ({time.time() - t0:.0f} s)", flush=True)
    complete = {name: np.concatenate(v) for name, v in rows.items() if sum(map(len, v)) == len(ears)}
    gts = EarSet(ears=ears).landmarks()
    fold_of = np.array(fold_of)
    results = {"code": provenance.code_version(), "time": provenance.now(), "folds": a.folds, "limit": a.limit,
               "rows": {}, "per_ear": {"ears": ears, "fold": fold_of.tolist()}}
    print(f"\n{'row':34s} {'mean mm':>8s} {'95% CI':>16s} {'along':>7s} {'across':>7s}")
    for name, P in complete.items():
        s = metric.summarize(P, gts, ears)
        results["rows"][name] = s
        results["per_ear"][name] = metric.ear_errors(P, gts).tolist()
        print(f"{name:34s} {s['mean_mm']:8.3f}  [{s['ci95_mm'][0]:.3f}, {s['ci95_mm'][1]:.3f}] "
              f"{s['along_mm']:7.3f} {s['across_mm']:7.3f}")
        if not name.startswith("oracle"):
            io.save_preds(out / f"{name}.npz", ears, P, fold_of, frame="canonical")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
