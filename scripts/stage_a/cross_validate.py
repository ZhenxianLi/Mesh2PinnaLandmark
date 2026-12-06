"""Cross-validation of stage A, with out-of-fold predictions for every resampling policy.

    python scripts/stage_a/cross_validate.py [--folds 0 1 2 3 4] [--components 60] [--alpha 3000]
        [--curvature-weight 8] [--iterations 12] [--corrector landmark] [--workers 2] [--limit N]
        [--tag NAME] [--write-oof] [--train-frac F --train-seed S]

For every fold, inside its guard: shape model from the registered training ears (build_correspondence.py),
curvature prior, surface fits of the training ears, bias corrector and resampling fractions, all from the
training ears; then the held-out ears are predicted from their meshes alone. Writes RUNS_DIR/stage_a/<tag>/:
oof_<policy>.npz, oof_<policy>_uncorrected.npz (canonical frame), and results.json with the statistics of every
policy, the per-ear errors and, per fold, the policy with the lowest error on the other folds. With all five
folds, oof_chosen.npz holds the predictions of that policy; --write-oof also copies them to
CACHE_DIR/oof_prior.npz, the prior of the surface line. --limit keeps the first N training and test ears of
every fold (smoke tests). --train-frac and --train-seed train every fold on a share of its training subjects
(learning curves; the registrations of build_correspondence.py with the same options), with at most one shape
component fewer than the training ears.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace

import numpy as np

from pinna205 import contours, folds, io, metric, pipeline, provenance, ssm, stage_a
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA
from pinna205.template import finalize

KINDS = ("corrected", "uncorrected")


def run_fold(fold: int, recipe: stage_a.Recipe, workers: int, limit: int | None, frac: float = 1.0,
             seed: int = 0):
    """Predictions of the held-out ears of one fold: {(kind, policy): (n_test, n_landmarks, 3)}."""
    t0 = time.time()
    train, test = folds.split(fold)
    train = folds.training_subset(train, frac, seed)
    subset = stage_a.subset_tag(frac, seed)
    if limit:
        train, test = train[:limit], test[:limit]
    recipe = replace(recipe, components=min(recipe.components, len(train) - 1))
    with folds.guard(fold) as guard:
        tpl = stage_a.load_template(fold, subset)
        vertex_sets = stage_a.load_registrations(fold, train, tpl, subset)
        train_ears, test_ears = EarSet(ears=train), EarSet(ears=test)
        resamplers = {p: contours.Resampler.fit(p, train_ears.landmarks()) for p in contours.POLICIES}
        bundle = stage_a.build_model(tpl, vertex_sets, recipe)
        fits = stage_a.fit_ears(bundle, list(train_ears) + list(test_ears), workers)
        stage_a.add_corrector(bundle, list(train_ears), fits[:len(train)], vertex_sets, recipe)
        t_fit = time.time()
        preds = {(k, p): [] for k in KINDS for p in contours.POLICIES}
        for ear, (coeffs, pose, _) in zip(test_ears, fits[len(train):]):
            for kind in KINDS:
                raw = pipeline.landmarks_of_fit(bundle, coeffs, pose, corrected=kind == "corrected")
                for p, r in resamplers.items():
                    preds[(kind, p)].append(finalize(raw, ear.mesh, r))
    if not guard.touched <= set(train):
        raise folds.FoldLeak(f"fold {fold}: labels outside the training ears were read")
    secs = [s for _, _, s in fits]
    info = {"fold": fold, "train_ears": len(train), "test_ears": len(test), "template": tpl.ear,
            "components": bundle.model.n_components,
            "stages": list(ssm.fit_stages(bundle.model.n_components, recipe.fit.stages)),
            "labels_read_in_guard": len(guard.touched), "fit_seconds_per_ear": float(np.mean(secs)),
            "fit_seconds": float(np.sum(secs)), "postprocess_seconds": time.time() - t_fit,
            "seconds": time.time() - t0}
    return test, {key: np.stack(v) for key, v in preds.items()}, info


def main() -> int:
    base = stage_a.Recipe()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(folds.n_folds())))
    ap.add_argument("--components", type=int, default=base.components)
    ap.add_argument("--alpha", type=float, default=base.corrector_alpha)
    ap.add_argument("--curvature-weight", type=float, default=base.fit.curvature_weight)
    ap.add_argument("--iterations", type=int, default=base.fit.iterations_per_stage)
    ap.add_argument("--corrector", choices=("landmark", "coefficient"), default=base.corrector)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--write-oof", action="store_true")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--train-seed", type=int, default=0)
    a = ap.parse_args()
    complete = sorted(a.folds) == list(range(folds.n_folds())) and not a.limit
    if a.write_oof and (not complete or a.train_frac < 1.0):
        ap.error("--write-oof needs all folds, all training ears and no --limit")
    fit = replace(base.fit, curvature_weight=a.curvature_weight, iterations_per_stage=a.iterations)
    recipe = replace(base, components=a.components, corrector=a.corrector, corrector_alpha=a.alpha, fit=fit)
    out = RUNS_DIR / "stage_a" / a.tag
    out.mkdir(parents=True, exist_ok=True)

    ears, fold_of, infos = [], [], []
    preds = {(k, p): [] for k in KINDS for p in contours.POLICIES}
    for fold in a.folds:
        test, P, info = run_fold(fold, recipe, a.workers, a.limit, a.train_frac, a.train_seed)
        ears += test
        fold_of += [fold] * len(test)
        infos.append(info)
        for key in preds:
            preds[key].append(P[key])
        print(f"fold {fold}: {info['train_ears']} training / {info['test_ears']} test ears, template "
              f"{info['template']}, {info['components']} components, fit {info['fit_seconds_per_ear']:.2f} s "
              f"per ear, {info['seconds']:.0f} s", flush=True)
    preds = {key: np.concatenate(v) for key, v in preds.items()}
    fold_of = np.array(fold_of)

    gts = EarSet(ears=ears).landmarks()          # evaluation only, after every fold is predicted
    errors = {key: metric.ear_errors(P, gts) for key, P in preds.items()}
    for (kind, p), P in preds.items():
        name = f"oof_{p}.npz" if kind == "corrected" else f"oof_{p}_{kind}.npz"
        io.save_preds(out / name, ears, P, fold_of, frame="canonical")
    corrected = {p: errors[("corrected", p)] for p in contours.POLICIES}
    choice = {fold: stage_a.choose_policy(fold, corrected, fold_of) for fold in a.folds}
    results = {"schema": SCHEMA.name, "code": provenance.code_version(), "time": provenance.now(),
               "recipe": asdict(recipe), "folds": a.folds, "limit": a.limit, "per_fold": infos,
               "train_frac": a.train_frac, "train_seed": a.train_seed,
               "summary": {p: metric.summarize(preds[("corrected", p)], gts, ears) for p in contours.POLICIES},
               "summary_uncorrected": {p: metric.summarize(preds[("uncorrected", p)], gts, ears)
                                       for p in contours.POLICIES},
               "fold_means": {f"{k}/{p}": {str(f): float(errors[(k, p)][fold_of == f].mean()) for f in a.folds}
                              for k, p in preds},
               "policy_choice": {str(f): c for f, c in choice.items()},
               "per_ear": {"ears": ears, "fold": fold_of.tolist(),
                           **{f"{k}/{p}": errors[(k, p)].tolist() for k, p in preds}}}
    if complete:
        chosen = np.stack([preds[("corrected", choice[f])][i] for i, f in enumerate(fold_of)])
        policy = np.array([choice[f] for f in fold_of])
        io.save_preds(out / "oof_chosen.npz", ears, chosen, fold_of, frame="canonical", policy=policy)
        results["summary_chosen"] = metric.summarize(chosen, gts, ears)
        if a.write_oof:
            io.save_preds(stage_a.OOF_PRIOR, ears, chosen, fold_of, frame="canonical", policy=policy)
            print(f"out-of-fold prior -> {stage_a.OOF_PRIOR}")
    (out / "results.json").write_text(json.dumps(results, indent=1))

    subjects = len({e.rsplit("_", 1)[0] for e in ears})
    print(f"\n{len(ears)} held-out ears, {subjects} subjects; mean error in mm")
    print(f"{'policy':10s} {'corrected':>10s} {'95% CI':>16s} {'along':>7s} {'across':>7s} "
          f"{'uncorrected':>12s}")
    for p in contours.POLICIES:
        s, u = results["summary"][p], results["summary_uncorrected"][p]
        print(f"{p:10s} {s['mean_mm']:10.3f}  [{s['ci95_mm'][0]:.3f}, {s['ci95_mm'][1]:.3f}] "
              f"{s['along_mm']:7.3f} {s['across_mm']:7.3f} {u['mean_mm']:12.3f}")
    print("policy chosen per fold on the other folds:", {f: c or "n/a" for f, c in choice.items()})
    if "summary_chosen" in results:
        print(f"chosen policy, five folds: {results['summary_chosen']['mean_mm']:.3f} mm")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
