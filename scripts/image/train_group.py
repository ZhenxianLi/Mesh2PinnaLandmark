"""Train one view group of the image line fold by fold, and write its out-of-fold predictions.

    python scripts/image/train_group.py GROUP [--folds 0,1,2,3,4] [--set KEY=VALUE ...] [--device D]
                                        [--train-frac F --train-seed S --tag TAG]
    python scripts/image/train_group.py GROUP --final [--set KEY=VALUE ...] [--device D]

Settings come from configs/image_groups.json (the defaults, then the group), then from --set, which overrides
training settings for a smoke run (for instance --set steps=20 pretrained=false batch=2). A crop-pose group
reads views/crop/<view>.npz; a canonical-pose group reads, for held-out fold k, the renders posed for that fold
(views/canonical_f<k>/), and with --final, which trains the model on all ears instead of the folds, those posed
for that model (views/canonical_final/).
The ears of a fold are those of the view cache. Fold k is trained under folds.guard(k) on the labels of its
training ears; its test ears are predicted afterwards, without their labels, and scored for the log only.
--train-frac keeps that share of the training subjects of every fold (both ears of a subject together, drawn
with --train-seed), for learning curves. Writes RUNS_DIR/image/<group>/ (<group>_<tag>/ with --tag): fold<k>.pt
and oof_f<k>.npz (pinna205.io.save_preds, canonical frame) per fold, or final.pt, and results.json and log.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from pinna205 import folds, io, metric
from pinna205.earset import EarSet
from pinna205.image import render
from pinna205.image.heatmap_net import get_device
from pinna205.image.image_line import checkpoint
from pinna205.image.net import make_input, n_channels
from pinna205.image.train import RUNS, Trainer, group, targets


def parse_set(items) -> dict:
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def logger(path):
    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(path, "a") as f:
            f.write(msg + "\n")
    return log


def train_on(g, cache, idx, device, log) -> Trainer:
    """A network of group g trained on the ears at positions idx of a view cache (labels read here)."""
    R = cache.view.R()
    X = np.stack([make_input(cache.depth[i], cache.normal[i], cache.mask[i], g.train.channels) for i in idx])
    labels = EarSet(ears=[cache.names[i] for i in idx]).landmarks()
    T = [cache.transform(i) for i in idx] if g.pose == "canonical" else None
    UV, VIS, DOFF = targets(labels, cache.depth[idx], cache.frame, R, cache.centre, T, g.train.occl_mm)
    trainer = Trainer(g.train, n_channels(g.train.channels), cache.frame.px, device=device)
    trainer.fit(X, UV, VIS, DOFF, log)
    return trainer


def subset(names, idx, frac: float, seed: int) -> np.ndarray:
    """The positions idx of the ears of a share of their subjects (pinna205.folds.training_subset, the subsets
    of every line of the estimator)."""
    keep = set(folds.training_subset([names[i] for i in idx], frac, seed))
    return np.array([i for i in idx if names[i] in keep], int)


def save(trainer, g, cache, path) -> None:
    ref = cache.reference if g.pose == "canonical" else None
    st = checkpoint(trainer, g.name, g.pose, g.view, cache.frame, cache.centre, cache.samples_per_px, ref)
    torch.save(st, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group")
    ap.add_argument("--folds", default="", help="comma list of held-out folds (default: all)")
    ap.add_argument("--final", action="store_true", help="train the model on all ears instead of the folds")
    ap.add_argument("--set", nargs="*", default=[], help="training settings KEY=VALUE")
    ap.add_argument("--device", default="")
    ap.add_argument("--views-dir", default=None, help=f"default {render.VIEW_DIR}")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true", help="train folds again that are done")
    a = ap.parse_args()

    g = group(a.group, parse_set(a.set))
    out = RUNS / (f"{g.name}_{a.tag}" if a.tag else g.name)
    out.mkdir(parents=True, exist_ok=True)
    log = logger(out / "log.txt")
    device = torch.device(a.device) if a.device else get_device()
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {"folds": {}}
    results.update(group=g.name, pose=g.pose, view=[g.view.theta, g.view.phi], px=g.px,
                   settings=asdict(g.train), train_frac=a.train_frac, train_seed=a.train_seed)
    log(f"group {g.name}: {g.train.arch}, pose {g.pose}, view {g.view.tag}, {g.train.steps} steps, "
        f"device {device}")

    def load(fold: int) -> render.ViewCache:
        path = render.cache_path(render.pose_set(g.pose, fold), g.view, a.views_dir)
        if not path.exists():
            raise SystemExit(f"{path} is missing; run scripts/image/build_views.py")
        return render.ViewCache.load(path)

    for k in [] if a.final else ([int(x) for x in a.folds.split(",")] if a.folds else range(folds.n_folds())):
        cache = load(k)
        if abs(cache.frame.px - g.px) > 1e-9:
            raise SystemExit(f"view cache at {cache.frame.px} mm per pixel, group at {g.px}")
        fold_of = np.array([folds.fold_of_ear(e) for e in cache.names])
        tr, te = np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
        if a.train_frac < 1.0:
            tr = subset(cache.names, tr, a.train_frac, a.train_seed)
        if not len(tr) or not len(te):
            log(f"fold {k}: {len(tr)} training and {len(te)} test ears in the view cache, skipped")
            continue
        if (out / f"oof_f{k}.npz").exists() and str(k) in results["folds"] and not a.force:
            log(f"fold {k}: done before, skipped (--force trains it again)")
            continue
        t0 = time.time()
        with folds.guard(k):
            trainer = train_on(g, cache, tr, device, lambda m: log(f"fold {k} {m}"))
        minutes = (time.time() - t0) / 60
        save(trainer, g, cache, out / f"fold{k}.pt")
        R = cache.view.R()
        names = [cache.names[i] for i in te]
        pose = [cache.transform(i) if g.pose == "canonical" else None for i in te]
        preds, confs = zip(*[trainer.predict_points(cache.depth[i], cache.normal[i], cache.mask[i], cache.frame,
                                                    R, cache.centre, t) for i, t in zip(te, pose)])
        io.save_preds(out / f"oof_f{k}.npz", names, np.stack(preds), fold=[k] * len(te), conf=np.stack(confs))
        err = metric.ear_errors(np.stack(preds), EarSet(ears=names).landmarks())
        results["folds"][str(k)] = {"train_ears": int(len(tr)), "test_ears": int(len(te)),
                                    "steps": trainer.steps_done, "seed": trainer.seed,
                                    "minutes": round(minutes, 2), "history": trainer.history,
                                    "lifted_error_mm": float(err.mean())}
        res_path.write_text(json.dumps(results, indent=1))
        log(f"fold {k}: {len(tr)} training ears, {minutes:.1f} min; {len(te)} test ears predicted, "
            f"error before combination {err.mean():.3f} mm")

    if a.final:
        cache = load(-1)
        t0 = time.time()
        # the same number of passes over the data as a fold model: steps x (all ears / training ears of a fold)
        steps = round(g.train.steps * len(cache.names) / len(folds.split(0)[0]))
        gf = replace(g, train=replace(g.train, steps=steps))
        log(f"final: {steps} steps")
        trainer = train_on(gf, cache, np.arange(len(cache.names)), device, lambda m: log(f"final {m}"))
        save(trainer, gf, cache, out / "final.pt")
        results["final"] = {"train_ears": len(cache.names), "steps": trainer.steps_done, "seed": trainer.seed,
                            "minutes": round((time.time() - t0) / 60, 2), "history": trainer.history}
        res_path.write_text(json.dumps(results, indent=1))
        log(f"final: {len(cache.names)} ears, {(time.time() - t0) / 60:.1f} min, written {out / 'final.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
