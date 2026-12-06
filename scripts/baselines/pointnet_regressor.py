"""Train and evaluate the PointNet++-style regression baseline (pinna205.baselines.pointnet) on the folds.

    python scripts/baselines/pointnet_regressor.py --folds all --device cuda
    python scripts/baselines/pointnet_regressor.py --fold 0 --epochs 2 --limit 8,2 --device cpu --tag smoke

Per fold, inside its guard and from its training ears only: the statistics of the network (mean shape, centre
and scale of the input, scale of the offsets) and the resampling fractions of the post-processing. The network
trains for a fixed number of epochs; the weights of the last epoch predict the held-out ears with test-time
augmentation, and the predictions are snapped onto the ear and resampled (--resample). With the default
--resample choose, every held-out ear is post-processed under the three policies and the merge picks, for each
fold, the policy with the lowest error on the other folds, the rule of every system of the benchmark. Outputs,
under RUNS_DIR/baselines/pointnet/<tag>/: model_fold<k>.pt, folds/fold<k>.npz and .json and, merged over the
folds written so far, oof.npz (canonical frame; `raw` holds the network output before post-processing, and
`points_<policy>` each post-processed version) and results.json. Folds may run in separate processes with the
same tag; --collect merges them once more at the end.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from pinna205 import baselines, contours, earset, folds
from pinna205.baselines import pointnet


def log_epoch(fold: int, epochs: int, n_train: int):
    def log(epoch: int, loss: float, seconds: float) -> None:
        if epoch < 3 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"  fold {fold} epoch {epoch + 1}/{epochs}: L1 {loss:.3f} mm, {seconds:.1f} s "
                  f"({seconds / n_train:.3f} s per ear)", flush=True)
    return log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--fold", type=int, help="one fold")
    which.add_argument("--folds", default="all", help="'all' or a comma-separated list")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--epochs", type=int, default=pointnet.Config.epochs)
    ap.add_argument("--batch", type=int, default=pointnet.Config.batch)
    ap.add_argument("--tta", type=int, default=pointnet.Config.tta)
    ap.add_argument("--resample", choices=(*contours.POLICIES, "choose"), default="choose")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    ap.add_argument("--limit", default=None, help="N[,M]: first N training and M test ears of a fold (smoke)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads; 0 keeps the default")
    ap.add_argument("--collect", action="store_true", help="only merge the folds already written under --tag")
    a = ap.parse_args()
    out = baselines.run_dir("pointnet", a.tag)
    if a.collect:
        report(baselines.collect(out, "pointnet", variants=("raw", *VARIANTS), choose=chosen(a.resample)))
        return 0
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    fold_ids = [a.fold] if a.fold is not None else baselines.parse_folds(a.folds)
    limit = baselines.parse_limit(a.limit)
    cfg = replace(pointnet.Config(), epochs=a.epochs, batch=a.batch, tta=a.tta)
    out.mkdir(parents=True, exist_ok=True)
    recipe = {"config": asdict(cfg), "resample": a.resample, "seed": a.seed, "limit": list(limit),
              "fixed_a_priori": "architecture, augmentation, optimiser, epochs, batch, TTA (Config)",
              "estimated_in_training_folds": ["mean shape", "input centre and scale", "offset scale",
                                              "resampling fractions (learned policy)"],
              "epoch_choice": "last epoch; no selection"}
    print(f"pointnet: folds {fold_ids}, device {device}, {cfg.epochs} epochs, batch {cfg.batch}, -> {out}",
          flush=True)
    results = None
    for k in fold_ids:
        train, test = baselines.fold_split(k, limit)
        t0 = time.time()
        clouds = {e: pointnet.ear_points(e, cfg.points, device=device) for e in train + test}
        t_points = time.time() - t0
        seed = a.seed * 100 + k
        t0 = time.time()
        with folds.guard(k) as g:
            reg, history = pointnet.train_fold(k, train, clouds, cfg, device, seed,
                                               log=log_epoch(k, cfg.epochs, len(train)))
            labels = baselines.canonical_labels(train)
            resamplers = {p: contours.Resampler.fit(p, labels) for p in contours.POLICIES}
            touched = sorted(g.touched)
        t_train = time.time() - t0
        t0 = time.time()
        raw = reg.predict(np.stack([clouds[e][0] for e in test]), np.stack([clouds[e][1] for e in test]),
                          seed=seed)
        meshes = [earset.CachedEar(e, earset.cache_path(e)).mesh for e in test]
        post = {f"points_{p}": np.stack([baselines.postprocess(x, m, r) for x, m in zip(raw, meshes)])
                for p, r in resamplers.items()}
        points = post[f"points_{'none' if a.resample == 'choose' else a.resample}"]
        t_pred = time.time() - t0
        torch.save(reg.state(), out / f"model_fold{k}.pt")
        stats = reg.stats
        info = {"recipe": recipe, "limited": limit != (None, None), "fold": k, "train_ears": len(train),
                "test_ears": test, "labels_read": len(touched), "parameters": pointnet.n_parameters(reg.net),
                "seed": seed, "device": device, "torch": torch.__version__,
                "stats": {"centre_mm": stats.centre.round(3).tolist(), "in_scale_mm": round(stats.in_scale, 4),
                          "out_scale_mm": round(stats.out_scale, 4)},
                "loss_mm": [round(v, 4) for v in history],
                "seconds": {"points": round(t_points, 1), "train": round(t_train, 1),
                            "predict": round(t_pred, 1),
                            "per_epoch_per_ear": round(t_train / max(cfg.epochs, 1) / max(len(train), 1), 4)}}
        baselines.save_fold(out, k, test, points, info, raw=raw, **post)
        results = baselines.collect(out, "pointnet", variants=("raw", *VARIANTS), choose=chosen(a.resample))
        print(f"fold {k}: {len(train)} training, {len(test)} test ears; train {t_train:.0f} s "
              f"({info['seconds']['per_epoch_per_ear']:.3f} s per epoch per ear), predict {t_pred:.1f} s",
              flush=True)
    if results is not None:
        report(results)
    return 0


VARIANTS = tuple(f"points_{p}" for p in contours.POLICIES)


def chosen(policy: str) -> tuple[str, ...]:
    return VARIANTS if policy == "choose" else ()


def report(results: dict) -> None:
    s, raw = results["summary"], results["summary_raw"]
    print(f"folds {results['folds_done']}, {s['ears']} ears: {s['mean_mm']:.3f} mm "
          f"(before post-processing {raw['mean_mm']:.3f} mm)")
    for e, v in results["per_ear_mm"].items():
        print(f"  {e}: {v:.3f} mm (raw {results['per_ear_raw_mm'][e]:.3f})")


if __name__ == "__main__":
    sys.exit(main())
