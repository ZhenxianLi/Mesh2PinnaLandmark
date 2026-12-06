"""Pretrain the prior-refining network on the synthetic ears of one fold.

    python scripts/surface/pretrain_synthetic.py --fold 0 [--epochs 8] [--pool CACHE_DIR/synthetic/fold0]
    python scripts/surface/pretrain_synthetic.py --final          # pool built from all ears

The pool (format in pinna205.deep.data.SyntheticTensorSet) holds synthetic ears drawn from the shape model of
the training ears of the fold, each with its exact landmarks and the prior that the fold's own stage-A fit
produced on it, so the prior misses the way stage A misses. Because every sample lies in the span of the
training ears, the pool adds density rather than information; the comparison with and without it is kept
(train_member.py --skip-pretrain). The pool for fold k must have been built for fold k, and is refused
otherwise.

The network is the one of the pretrained families (pre, canpre) in configs/surface_members.json and the loss
is theirs (Huber loss of the landmark distance). The weights go to RUNS_DIR/surface/pretrain/fold<k>.pt (or
final.pt), where train_member.py takes them as the initial weights of those families.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pinna205 import folds, provenance
from pinna205.deep import registry
from pinna205.deep.data import SyntheticTensorSet, pool_dir
from pinna205.deep.model import LandmarkDiffusionNet, landmark_loss, save_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int)
    g.add_argument("--final", action="store_true")
    ap.add_argument("--family", default="pre", help="family whose network and loss are pretrained",
                    choices=[f for f, v in registry.FAMILIES.items() if v["pretrain"]])
    ap.add_argument("--pool", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    fold = None if a.final else a.fold
    if fold is not None and not 0 <= fold < folds.n_folds():
        ap.error(f"no fold {fold}")
    tag = "final" if fold is None else f"fold{fold}"
    recipe = registry.family_recipe(a.family)
    cfg = registry.model_config(recipe)
    device = torch.device(a.device)
    ds = SyntheticTensorSet(a.pool or pool_dir(fold), device, fold=fold, k_eig=cfg.k_eig,
                            prior_sigma=cfg.prior_sigma, cache_size=a.cache_size)
    if not len(ds):
        print(f"no synthetic ears in {ds.dir}")
        return 1
    torch.manual_seed(a.seed)
    model = LandmarkDiffusionNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 2 * len(ds)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warm))
    rng = np.random.default_rng(a.seed)
    print(f"pretraining {a.family} for {tag} on {len(ds)} synthetic ears from {ds.dir}, {device}", flush=True)
    log, t_start = [], time.time()
    for epoch in range(1, a.epochs + 1):
        t0, tot, skipped = time.time(), 0.0, 0
        model.train()
        for i in rng.permutation(len(ds)):
            s = ds.get(int(i))
            pos = model.predict(s.features, s.ops, s.prior)
            loss, dist = landmark_loss(pos, s.target, recipe["huber_delta"])
            if not torch.isfinite(loss):
                skipped += 1
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if not torch.isfinite(gn):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.step()
            sched.step()
            tot += float(dist.mean().detach())
        log.append({"epoch": epoch, "train_mm": tot / max(1, len(ds) - skipped), "skipped": skipped,
                    "seconds": time.time() - t0})
        print(f"  epoch {epoch:2d}/{a.epochs}  synthetic {log[-1]['train_mm']:.4f} mm  "
              f"({log[-1]['seconds']:.0f} s{', skipped ' + str(skipped) if skipped else ''})", flush=True)
    out = a.out or registry.PRETRAIN_DIR / f"{tag}.pt"
    save_checkpoint(out, model.state_copy(), None, pool=str(ds.dir), family=a.family, epochs=a.epochs)
    out.with_suffix(".json").write_text(json.dumps(
        {"pool": str(ds.dir), "pool_manifest": ds.manifest, "family": a.family, "model": cfg.to_dict(),
         "epochs": a.epochs, "lr": a.lr, "seed": a.seed, "log": log, "code": provenance.code_version(),
         "finished": provenance.now()}, indent=1))
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
