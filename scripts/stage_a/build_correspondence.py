"""Template and landmark-constrained registrations of one fold: the input of its shape model.

    python scripts/stage_a/build_correspondence.py --fold K [--faces 4000] [--weight 5] [--inner 3]
                                                   [--workers 2] [--limit N] [--force]
                                                   [--train-frac F --train-seed S]

The template is the training ear of fold K closest to the Procrustes mean of the training labels, decimated to
about --faces faces. It is registered by non-rigid ICP with the landmark term to every training ear of fold K,
inside the guard of the fold; --fold -1 uses all ears (the model of all folds). Writes CACHE_DIR/stage_a/foldK
(fold_all for -1): template.npz, registered/<ear>.npz and registration.json. A registration made from the same
template with the same settings is kept unless --force. --limit registers the first N training ears only.
--train-frac and --train-seed restrict fold K to a share of its training subjects (learning curves,
pinna205.folds.training_subset); the template is then chosen among those ears and the files go to
foldK_<subset>.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace

import numpy as np

from pinna205 import pipeline, provenance, stage_a
from pinna205.earset import EarSet


def register_all(fold: int, ears: list[str], config, workers: int, subset: str = ""):
    """(ear, statistics or the exception raised) for every ear, in the order they finish."""
    if workers <= 1:
        for e in ears:
            try:
                yield e, stage_a.register_ear(fold, e, config, subset=subset)
            except Exception as exc:  # noqa: BLE001 - report every ear, fail at the end
                yield e, exc
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(stage_a.register_ear, fold, e, config, subset=subset): e for e in ears}
        for job in as_completed(jobs):
            try:
                yield jobs[job], job.result()
            except Exception as exc:  # noqa: BLE001 - report every ear, fail at the end
                yield jobs[job], exc


def main() -> int:
    recipe = stage_a.Recipe()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, required=True, help="0 to 4, or -1 for all ears")
    ap.add_argument("--faces", type=int, default=recipe.template_faces)
    ap.add_argument("--weight", type=float, default=recipe.registration.landmark_weight)
    ap.add_argument("--inner", type=int, default=recipe.registration.inner_iterations)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--train-seed", type=int, default=0)
    a = ap.parse_args()
    subset = stage_a.subset_tag(a.train_frac, a.train_seed)
    config = replace(recipe.registration, landmark_weight=a.weight, inner_iterations=a.inner)
    t0 = time.time()
    with stage_a.fold_guard(a.fold):
        names = stage_a.training_ears(a.fold, a.train_frac, a.train_seed)
        tpl = stage_a.build_template(a.fold, EarSet(ears=names), a.faces)
        stage_a.save_template(a.fold, tpl, subset)
        print(f"fold {a.fold}: template {tpl.ear}, {len(tpl.mesh.vertices)} vertices, {len(tpl.mesh.faces)} "
              f"faces, embedding error {tpl.verify():.1e} mm -> {stage_a.fold_dir(a.fold, subset)}", flush=True)
        wanted = names[:a.limit] if a.limit else names
        todo = [e for e in wanted if a.force or not stage_a.is_registered(a.fold, e, tpl, config, subset)]
        print(f"{len(todo)} of {len(wanted)} training ears to register, {a.workers} workers", flush=True)
        done, failed, t1 = [], [], time.time()
        for n, (ear, r) in enumerate(register_all(a.fold, todo, config, a.workers, subset), 1):
            if isinstance(r, Exception):
                failed.append(ear)
                print(f"  {ear} failed: {type(r).__name__}: {r}", flush=True)
            else:
                done.append(r)
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} ({time.time() - t1:.0f} s)", flush=True)

    per_ear = {}
    for e in wanted:
        if e not in failed and stage_a.registration_path(a.fold, e, subset).exists():
            d = pipeline.load_npz(stage_a.registration_path(a.fold, e, subset))
            per_ear[e] = {"landmark_residual_mm": float(d["landmark_residual_mm"]),
                          "surface_mm": float(d["surface_mm"])}
    res = np.array([v["landmark_residual_mm"] for v in per_ear.values()])
    surf = np.array([v["surface_mm"] for v in per_ear.values()])
    secs = [r["seconds"] for r in done]
    report = {"fold": a.fold, "template": tpl.ear, "template_id": stage_a.template_id(tpl),
              "template_vertices": len(tpl.mesh.vertices), "template_faces": len(tpl.mesh.faces),
              "target_faces": a.faces, "embedding_error_mm": tpl.verify(), "registration": asdict(config),
              "limit": a.limit, "train_frac": a.train_frac, "train_seed": a.train_seed,
              "registered": len(per_ear), "failed": failed,
              "seconds_per_ear": float(np.mean(secs)) if secs else None, "seconds": time.time() - t0,
              "code": provenance.code_version(), "time": provenance.now(), "ears": per_ear}
    (stage_a.fold_dir(a.fold, subset) / "registration.json").write_text(json.dumps(report, indent=1))
    if len(res):
        print(f"{len(res)} ears registered: landmark residual mean {res.mean():.3f} mm, max {res.max():.3f} "
              f"mm; distance to the surface mean {surf.mean():.3f} mm")
    if secs:
        print(f"{np.mean(secs):.1f} s per ear in a worker; {time.time() - t0:.0f} s in all")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
