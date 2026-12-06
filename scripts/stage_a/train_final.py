"""Train the stage A bundle on all ears.

    python scripts/stage_a/train_final.py [--policy auto] [--cv-tag default] [--components 60] [--alpha 3000]
        [--curvature-weight 8] [--iterations 12] [--corrector landmark] [--workers 2] [--limit N]

The recipe of the cross-validation, on the registrations of all ears (build_correspondence.py --fold -1). With
--policy auto the resampling policy is the one with the lowest out-of-fold error over the five folds in
RUNS_DIR/stage_a/<cv-tag>/results.json. Writes MODEL_DIR/stage_a: npz files that record the landmark schema,
and bundle.json. --limit trains on the first N ears (smoke tests).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace

import numpy as np

from pinna205 import contours, folds, pipeline, provenance, stage_a
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA


def policy_from_cv(tag: str) -> str:
    """The policy with the lowest mean out-of-fold error of a complete cross-validation."""
    path = RUNS_DIR / "stage_a" / tag / "results.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run cross_validate.py --tag {tag}, or give --policy")
    r = json.loads(path.read_text())
    if sorted(r["folds"]) != list(range(folds.n_folds())) or r["limit"]:
        raise SystemExit(f"{path} does not cover all folds without --limit; give --policy")
    per_ear = r["per_ear"]
    errors = {p: per_ear[f"corrected/{p}"] for p in contours.POLICIES}
    return stage_a.choose_policy(-1, errors, per_ear["fold"])


def main() -> int:
    base = stage_a.Recipe()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", choices=("auto", *contours.POLICIES), default="auto")
    ap.add_argument("--cv-tag", default="default")
    ap.add_argument("--components", type=int, default=base.components)
    ap.add_argument("--alpha", type=float, default=base.corrector_alpha)
    ap.add_argument("--curvature-weight", type=float, default=base.fit.curvature_weight)
    ap.add_argument("--iterations", type=int, default=base.fit.iterations_per_stage)
    ap.add_argument("--corrector", choices=("landmark", "coefficient"), default=base.corrector)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    fit = replace(base.fit, curvature_weight=a.curvature_weight, iterations_per_stage=a.iterations)
    recipe = replace(base, components=a.components, corrector=a.corrector, corrector_alpha=a.alpha, fit=fit)
    policy = policy_from_cv(a.cv_tag) if a.policy == "auto" else a.policy
    t0 = time.time()

    names = folds.ears()[:a.limit] if a.limit else folds.ears()
    tpl = stage_a.load_template(-1)
    vertex_sets = stage_a.load_registrations(-1, names, tpl)
    ears = EarSet(ears=names)
    labels = ears.landmarks()
    resampler = contours.Resampler.fit(policy, labels)
    bundle, fits = stage_a.train(tpl, list(ears), vertex_sets, recipe, resampler, a.workers)
    in_sample = np.mean([np.linalg.norm(pipeline.landmarks_of_fit(bundle, c, pose) - x, axis=1).mean()
                         for (c, pose, _), x in zip(fits, labels)])
    bundle.save(stage_a.BUNDLE_DIR)

    # the bundle read back must predict exactly what the bundle in memory predicts
    check = pipeline.predict_ear(pipeline.ModelBundle.load(stage_a.BUNDLE_DIR), ears[0].mesh, ears[0].curvature)
    drift = float(np.abs(check - pipeline.predict_ear(bundle, ears[0].mesh, ears[0].curvature)).max())
    if drift > 1e-9:
        raise RuntimeError(f"the saved bundle predicts {drift:.2e} mm away from the trained one")
    secs = [s for _, _, s in fits]
    manifest = {"schema": SCHEMA.name, "code": provenance.code_version(), "time": provenance.now(),
                "recipe": asdict(recipe), "policy": policy, "ears": len(names), "limit": a.limit,
                "template": tpl.ear, "template_id": stage_a.template_id(tpl),
                "vertices": bundle.model.n_vertices, "components": bundle.model.n_components,
                "in_sample_mm": float(in_sample),
                "fit_seconds_per_ear": float(np.mean(secs)), "seconds": time.time() - t0,
                "files": sorted(p.name for p in stage_a.BUNDLE_DIR.glob("*.npz"))}
    (stage_a.BUNDLE_DIR / "bundle.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(names)} ears, {bundle.model.n_components} components, policy {policy}; in-sample landmark "
          f"error before post-processing {in_sample:.3f} mm; {np.mean(secs):.2f} s per fit, "
          f"{time.time() - t0:.0f} s in all -> {stage_a.BUNDLE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
