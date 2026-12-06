"""Train and evaluate the active shape model baseline (pinna205.baselines.asm) on the folds of the benchmark.

    python scripts/baselines/asm.py --folds all
    python scripts/baselines/asm.py --fold 0 --limit all,4 --tag smoke

Per fold, inside its guard and from its training ears only: the settings of the ASM (profile length, search
range, kept shape variance, iterations; cross-validation over the four training folds, or the a-priori values
of asm.Config with --grid fixed), its shape and profile models, the resampling policy of the post-processing
(--resample cv: the policy with the smallest 3D error of the lifted cross-validated fits of the training ears)
and its fractions. Every depth image is rendered from the cached ear crop, so a test ear contributes only its
mesh. The 2D result is lifted onto the ear as the labels were and then snapped and resampled. The reference is
the start of the search, the mean training shape at the mean position, taken through the same lifting and
post-processing. Outputs, under RUNS_DIR/baselines/asm/<tag>/: folds/fold<k>.npz and .json and, merged over
the folds written so far, oof.npz (canonical frame; `raw` = lifted, before resampling; `reference`; `pixels` =
the 2D result) and results.json; --collect merges folds run in separate processes once more at the end. As a
diagnostic, the fold file also reports the error of lifting the published 2D labels of the test ears the same
way: the floor of any method that finds the 2D landmarks.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict

import numpy as np

from pinna205 import baselines, contours, earset, folds, metric
from pinna205.baselines import asm

VARIANTS = ("raw", "reference")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--fold", type=int, help="one fold")
    which.add_argument("--folds", default="all", help="'all' or a comma-separated list")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--grid", choices=("cv", "fixed"), default="cv",
                    help="cv: settings chosen by cross-validation over the training folds; fixed: asm.Config")
    ap.add_argument("--resample", choices=(*contours.POLICIES, "cv"), default="cv",
                    help="a policy, or cv: chosen by cross-validation over the training folds")
    ap.add_argument("--limit", default=None, help="N[,M]: first N training and M test ears of a fold (smoke)")
    ap.add_argument("--collect", action="store_true", help="only merge the folds already written under --tag")
    a = ap.parse_args()
    out = baselines.run_dir("asm", a.tag)
    if a.collect:
        report(baselines.collect(out, "asm", variants=VARIANTS, extras=("pixels",)))
        return 0
    fold_ids = [a.fold] if a.fold is not None else baselines.parse_folds(a.folds)
    limit = baselines.parse_limit(a.limit)
    out.mkdir(parents=True, exist_ok=True)
    base = asm.Config()
    recipe = {"grid": {k: list(v) for k, v in asm.GRID.items()} if a.grid == "cv" else None,
              "selection": ("cross-validation over the four training folds, mean 2D distance in pixels"
                            if a.grid == "cv" else "fixed a priori"),
              "config_defaults": asdict(base), "resample": a.resample, "limit": list(limit),
              "fixed_a_priori": ["levels", "n_sigma", "ridge", "profile feature (normalised derivative)",
                                 "initialisation (mean training shape at the mean position)",
                                 "stopping (fixed iterations per level, or a fixed point)"],
              "estimated_in_training_folds": ["shape model", "profile models", "start shape",
                                              "settings in the grid", "resampling policy (cv)",
                                              "resampling fractions (learned policy)"],
              "images": "rendered from the cached ear crop with fantini.render_depth, training and test ears"}
    print(f"asm: folds {fold_ids}, settings {a.grid}, resampling {a.resample}, -> {out}", flush=True)
    results = None
    for k in fold_ids:
        train, test = baselines.fold_split(k, limit)
        t0 = time.time()
        crops = {e: earset.CachedEar(e, earset.cache_path(e)) for e in train + test}
        images = {e: asm.render(c.vertices) for e, c in crops.items()}
        t_render = time.time() - t0
        t0 = time.time()
        with folds.guard(k) as g:
            model, table, fits = asm.train_fold(k, train, images, config=None if a.grid == "cv" else base)
            labels = baselines.canonical_labels(train)
            policy, policy_mm = a.resample, {}
            if a.resample == "cv":
                policy, policy_mm = asm.choose_resampling(fits, [images[e] for e in train],
                                                          [crops[e].mesh for e in train], labels,
                                                          [folds.fold_of_ear(e) for e in train])
            resampler = contours.Resampler.fit(policy, labels if policy == "learned" else None)
            touched = sorted(g.touched)
        t_train = time.time() - t0
        t0 = time.time()
        pixels, raw, points, reference = [], [], [], []
        for e in test:
            mesh, img = crops[e].mesh, images[e]
            pixels.append(model.search(img))
            raw.append(asm.lift(pixels[-1], img, mesh))
            points.append(baselines.postprocess(raw[-1], mesh, resampler))
            reference.append(baselines.postprocess(asm.lift(model.start, img, mesh), mesh, resampler))
        t_fit = time.time() - t0
        # after the predictions and outside the guard: the published 2D labels lifted the same way
        floor = [asm.lift(p, images[e], crops[e].mesh) for e, p in zip(test, asm.pixel_labels(test))]
        floor_mm = metric.ear_errors(np.stack(floor), baselines.canonical_labels(test))
        info = {"recipe": recipe, "limited": limit != (None, None), "fold": k, "train_ears": len(train),
                "test_ears": test, "labels_read": len(touched), "model": asm.describe(model),
                "cv_pixel_error": min(r["pixel_error"] for r in table),
                "resample": policy, "resample_cv_mm": policy_mm, "selection": table,
                "label_lift_mm": {e: round(float(v), 4) for e, v in zip(test, floor_mm)},
                "seconds": {"render": round(t_render, 1), "train": round(t_train, 1), "fit": round(t_fit, 1),
                            "fit_per_ear": round(t_fit / max(len(test), 1), 3)}}
        baselines.save_fold(out, k, test, np.stack(points), info, raw=np.stack(raw),
                            reference=np.stack(reference), pixels=np.stack(pixels))
        results = baselines.collect(out, "asm", variants=VARIANTS, extras=("pixels",))
        print(f"fold {k}: {len(train)} training, {len(test)} test ears; settings {asdict(model.config)}, "
              f"{model.shape.n_modes} shape modes, resampling {policy} {policy_mm}; train {t_train:.0f} s, "
              f"fit {t_fit:.1f} s; lifted labels {floor_mm.mean():.3f} mm", flush=True)
    if results is not None:
        report(results)
    return 0


def report(results: dict) -> None:
    s, raw, ref = results["summary"], results["summary_raw"], results["summary_reference"]
    print(f"folds {results['folds_done']}, {s['ears']} ears: {s['mean_mm']:.3f} mm (before resampling "
          f"{raw['mean_mm']:.3f} mm; reference {ref['mean_mm']:.3f} mm)")
    for e, v in results["per_ear_mm"].items():
        print(f"  {e}: {v:.3f} mm (raw {results['per_ear_raw_mm'][e]:.3f}, "
              f"reference {results['per_ear_reference_mm'][e]:.3f})")


if __name__ == "__main__":
    sys.exit(main())
