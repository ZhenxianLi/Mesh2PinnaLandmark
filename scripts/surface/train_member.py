"""Train one member of the surface line on one fold, on all five folds, or on all ears.

    python scripts/surface/train_member.py --member pre_s0 --fold 0
    python scripts/surface/train_member.py --member canon_s1 --all-folds
    python scripts/surface/train_member.py --member canon_s1 --final       # the model trained on all ears

--member takes the recipe of a registered member (configs/surface_members.json, pinna205.deep.registry);
--family with the options below trains other recipes, and the defaults of the options are the registered
recipe. The loss is the Huber loss of the landmark distance, plus the heatmap loss for the hm families.
Epochs are fixed in advance: the last epoch is kept (--select last), and from --snap-from on every evaluation
also stores the weights and the test predictions, which scripts/surface/merge_snapshots.py averages. Nothing
is chosen on the test fold.

Fold honesty: the canonical reference of the canonical-pose families and the learned resampling positions are
estimated inside folds.guard(k) from the training ears, and every training epoch runs inside the guard, so a
label of the held-out fold cannot enter training. The prior is the out-of-fold stage-A prior (--prior); the
families that use it are initialised from the synthetic pretraining of the same fold
(scripts/surface/pretrain_synthetic.py) unless --skip-pretrain.

Outputs, under RUNS_DIR/surface/<name>/:
    member.json                  recipe, schema and prior file, shared by all models of the member
    fold<k>.pt                   last-epoch weights, with the canonical reference when one is used
    fold<k>_snaps.pt             weights of every evaluation from --snap-from on
    fold<k>_preds.npz            last-epoch out-of-fold predictions (io.save_preds, canonical frame)
    snapshots/fold<k>_e<E>.npz   out-of-fold predictions of every snapshot
    fold<k>_results.json         training log, errors, timing and the reload check
    final.pt, final_snaps.pt, final_results.json      with --final
"""
from __future__ import annotations

import argparse
import os
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pinna205 import folds, io, provenance
from pinna205.deep import registry
from pinna205.deep.data import (PRIOR_FILE, AugmentConfig, EarTensorSet, canonical_reference, fit_resampler,
                                load_priors)
from pinna205.deep.model import (LandmarkDiffusionNet, heatmap_loss, landmark_loss, load_checkpoint,
                                 save_checkpoint, save_snapshots)
from pinna205.schema import SCHEMA

R = registry.RECIPE
# options that describe the run rather than the recipe; they may differ between the models of one member
RUN_KEYS = {"member", "name", "fold", "all_folds", "final", "device", "threads", "cache_device", "cache_size",
            "ears", "out", "init", "skip_pretrain"}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--member", default=None, help="registered member whose recipe is used")
    ap.add_argument("--family", choices=sorted(registry.FAMILIES), default=None)
    ap.add_argument("--name", default=None, help="run directory (default: the member, or <family>_s<seed>)")
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fold", type=int, default=0)
    g.add_argument("--all-folds", action="store_true")
    g.add_argument("--final", action="store_true", help="train on all ears; writes final.pt")
    ap.add_argument("--epochs", type=int, default=R["epochs"])
    ap.add_argument("--sched", choices=["cosine", "const"], default=R["sched"])
    ap.add_argument("--select", choices=["last"], default=R["select"],
                    help="the kept epoch; never chosen on the test fold")
    ap.add_argument("--snap-from", type=int, default=R["snap_from"], help="0: no snapshots")
    ap.add_argument("--eval-every", type=int, default=R["eval_every"])
    ap.add_argument("--lr", type=float, default=R["lr"])
    ap.add_argument("--width", type=int, default=R["width"])
    ap.add_argument("--blocks", type=int, default=R["blocks"])
    ap.add_argument("--k-eig", type=int, default=R["k_eig"])
    ap.add_argument("--dropout", type=float, default=R["dropout"])
    ap.add_argument("--huber-delta", type=float, default=R["huber_delta"])
    ap.add_argument("--prior-sigma", type=float, default=R["prior_sigma"])
    ap.add_argument("--pool-sigma", type=float, default=R["pool_sigma"])
    ap.add_argument("--max-shift", type=float, default=R["max_shift"])
    ap.add_argument("--temperature", type=float, default=R["temperature"],
                    help="default: 1.0 for the scratch head, 0.3 for the heatmap head")
    ap.add_argument("--gain", type=float, default=R["gain"], help="gain of the heatmap head, default 10")
    ap.add_argument("--hm-sigma", type=float, default=R["hm_sigma"])
    ap.add_argument("--aug-ear-rot", type=float, default=R["aug_ear_rot"], help="degrees")
    ap.add_argument("--aug-ear-scale", type=float, default=R["aug_ear_scale"], help="fraction, e.g. 0.08")
    # family settings: None takes the value of the family
    ap.add_argument("--head", choices=["scratch", "displace", "heatmap"], default=None)
    ap.add_argument("--canon", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--pretrain", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--hm-weight", type=float, default=None)
    ap.add_argument("--aug-prior-rot", type=float, default=None, help="degrees")
    ap.add_argument("--aug-prior-shift", type=float, default=None, help="mm")
    ap.add_argument("--aug-prior-noise", type=float, default=None, help="mm")
    ap.add_argument("--resample", choices=["none", "uniform", "learned"], default=R["resample"],
                    help="refinement of the predictions on the surface (the policy is chosen elsewhere)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="learning curves: share of training subjects")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--prior", type=Path, default=PRIOR_FILE)
    ap.add_argument("--init", default=None, help="initial weights; {model} becomes fold<k> or final "
                    "(default for the pretrained families: RUNS_DIR/surface/pretrain/{model}.pt)")
    ap.add_argument("--skip-pretrain", action="store_true", help="control arm: no synthetic pretraining")
    ap.add_argument("--ears", nargs="+", default=None, help="restrict to these ears (smoke tests)")
    ap.add_argument("--cache-size", type=int, default=R["cache_size"])
    ap.add_argument("--cache-device", default=os.environ.get("P205_CACHE_DEVICE") or None,
                    help="keep the ear cache here (e.g. cpu), stage each ear (default: P205_CACHE_DEVICE, else the "
                         "compute device)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="default: RUNS_DIR/surface/<name>")
    return ap


def parse(argv=None) -> argparse.Namespace:
    ap = parser()
    first, _ = ap.parse_known_args(argv)
    if first.member:
        ap.set_defaults(**registry.member_recipe(first.member))
    a = ap.parse_args(argv)
    if a.family is None:
        ap.error("give --member or --family")
    fam = registry.FAMILIES[a.family]
    for key in ("head", "canon", "pretrain", "hm_weight", "aug_prior_rot", "aug_prior_shift",
                "aug_prior_noise"):
        if getattr(a, key) is None:
            setattr(a, key, fam.get(key, R.get(key)))
    suffix = ""
    if a.skip_pretrain:
        suffix = "_nopretrain" if a.pretrain else ""
        a.pretrain = False
    a.name = a.name or (a.member or registry.member_name(a.family, a.seed)) + suffix
    a.out = a.out or registry.member_dir(a.name)
    return a


def recipe_of(a: argparse.Namespace) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k not in RUN_KEYS}


def write_member(a: argparse.Namespace) -> None:
    """member.json; refuses to mix two recipes in one member directory."""
    doc = {"schema": SCHEMA.name, "name": a.name, "family": registry.family_of(vars(a)) or a.name,
           "recipe": recipe_of(a), "prior": str(a.prior)}
    path = a.out / "member.json"
    if path.exists():
        old = json.loads(path.read_text())
        if {k: old.get(k) for k in doc} != json.loads(json.dumps(doc)):
            raise SystemExit(f"{path} holds another recipe; use another --name")
    a.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**doc, "code": provenance.code_version()}, indent=1))


def lr_factor(step: int, warm: int, total: int, sched: str) -> float:
    """Linear warm-up over two epochs, then constant or a cosine decay to 2 % of the peak."""
    if step < warm:
        return (step + 1) / warm
    if sched == "const":
        return 1.0
    t = min(1.0, (step - warm) / max(1, total - warm))
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * t))


def epoch_order(rng: np.random.Generator, idx: list[int], steps: int) -> np.ndarray:
    """The ears of one epoch: fresh random orders of idx cut at steps (one permutation when steps == len(idx))."""
    return np.concatenate([rng.permutation(idx) for _ in range(-(-steps // len(idx)))])[:steps]


def errors(preds: dict, ds: EarTensorSet) -> dict[str, float]:
    """Mean distance per ear; reads the labels, so only for evaluation outside the fold guard."""
    return {n: float(np.linalg.norm(p - ds.ears[ds.index(n)].landmarks, axis=1).mean())
            for n, p in preds.items()}


def train_model(model_tag: str, a: argparse.Namespace, priors: dict, device) -> dict:
    """Train the model of one fold ("fold<k>") or of all ears ("final"); returns its results."""
    final = model_tag == "final"
    k = None if final else int(model_tag[4:])
    names = a.ears or folds.ears()
    train = names if final else [e for e in names if folds.fold_of_ear(e) != k]
    test = [] if final else [e for e in names if folds.fold_of_ear(e) == k]
    # an epoch is one pass over the whole training set; a subset of a learning curve keeps its number of steps
    epoch_steps = len(train)
    train = folds.training_subset(train, a.train_frac, a.train_seed)
    guard = contextlib.nullcontext if final else (lambda: folds.guard(k))
    with guard():
        ref = canonical_reference([priors[e] for e in train]) if a.canon else None
        resampler = fit_resampler(a.resample, train)
    cfg = registry.model_config(vars(a))
    aug = AugmentConfig(ear_rotation_deg=a.aug_ear_rot, ear_scale=a.aug_ear_scale,
                        prior_rotation_deg=a.aug_prior_rot, prior_translation_mm=a.aug_prior_shift,
                        prior_noise_mm=a.aug_prior_noise)
    ds = EarTensorSet(train + test, priors, device, k_eig=a.k_eig, prior_sigma=a.prior_sigma,
                      use_prior=cfg.uses_prior, augment=aug, canon_ref=ref, cache_size=a.cache_size,
                      cache_device=a.cache_device)
    train_idx = list(range(len(train)))
    test_idx = list(range(len(train), len(train) + len(test)))
    monitor = test_idx or train_idx[:8]      # the model on all ears is watched in-sample

    torch.manual_seed(a.seed)
    model = LandmarkDiffusionNet(cfg).to(device)
    init = None
    if a.pretrain:
        init = (a.init or str(registry.PRETRAIN_DIR / "{model}.pt")).format(model=model_tag)
        if not Path(init).exists():
            raise SystemExit(f"no pretrained weights {init}; run scripts/surface/pretrain_synthetic.py "
                             "or pass --skip-pretrain")
    elif a.init:
        init = a.init.format(model=model_tag)
    if init:
        model.load_state_dict(load_checkpoint(init)["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm, total = 2 * epoch_steps, a.epochs * epoch_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, warm, total, a.sched))
    rng = np.random.default_rng((a.seed, folds.n_folds() if final else k))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.name} {model_tag}: {len(train)} training / {len(test)} test ears, {epoch_steps} steps per epoch, "
          f"{n_params / 1e6:.2f} M parameters, head {cfg.head}, canonical pose {a.canon}, "
          f"init {init or 'random'}, {device}", flush=True)

    log, snaps, snap_preds, preds = [], {}, {}, {}
    t_start, t_train = time.time(), 0.0
    for epoch in range(1, a.epochs + 1):
        t0, tot, skipped = time.time(), 0.0, 0
        with guard():
            model.train()
            for i in epoch_order(rng, train_idx, epoch_steps):
                s = ds.augmented(int(i), rng) if aug.active() else ds.get(int(i))
                pos, logits = model.outputs(s.features, s.ops, s.prior)
                loss, dist = landmark_loss(pos, s.target, a.huber_delta)
                if logits is not None and a.hm_weight > 0:
                    loss = loss + a.hm_weight * heatmap_loss(logits, s.ops, s.target, a.hm_sigma)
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
        t_train += time.time() - t0
        if epoch % a.eval_every and epoch != a.epochs:
            continue
        preds = ds.predict(model, monitor, resampler)
        err = errors(preds, ds)
        prior_err = float(np.mean([np.linalg.norm(priors[n] - ds.ears[ds.index(n)].landmarks, axis=1).mean()
                                   for n in preds]))
        if a.snap_from and epoch >= a.snap_from:
            snaps[epoch] = model.state_copy()
            snap_preds[epoch] = preds
        key = "test_mm" if test else "monitor_mm"
        log.append({"epoch": epoch, "train_mm": tot / max(1, epoch_steps - skipped),
                    key: float(np.mean(list(err.values()))), "prior_mm": prior_err, "skipped": skipped,
                    "minutes": (time.time() - t_start) / 60})
        print(f"  epoch {epoch:3d}  train {log[-1]['train_mm']:.3f}  {'test' if test else 'in-sample'} "
              f"{log[-1][key]:.4f} (prior {prior_err:.4f})  {log[-1]['minutes']:.1f} min"
              f"{'  skipped ' + str(skipped) if skipped else ''}", flush=True)

    out = a.out
    ck = out / f"{model_tag}.pt"
    save_checkpoint(ck, model.state_copy(), ref, epoch=a.epochs)
    if snaps:
        save_snapshots(out / f"{model_tag}_snaps.pt", snaps, ref)
    if test:
        fold_of = [k] * len(test)
        io.save_preds(out / f"{model_tag}_preds.npz", list(preds), np.stack(list(preds.values())), fold_of)
        (out / "snapshots").mkdir(exist_ok=True)
        for e, p in snap_preds.items():
            io.save_preds(out / "snapshots" / f"{model_tag}_e{e:03d}.npz", list(p), np.stack(list(p.values())),
                          fold_of)

    # Reload check: a fresh model and a fresh data set must reproduce the logged last-epoch predictions; this
    # catches a checkpoint that is not the evaluated weights.
    check = list(preds)[:8]
    ck_doc = load_checkpoint(ck)
    fresh = LandmarkDiffusionNet(cfg).to(device)
    fresh.load_state_dict(ck_doc["state"])
    ds_check = EarTensorSet(check, priors, device, k_eig=a.k_eig, prior_sigma=a.prior_sigma,
                            use_prior=cfg.uses_prior, canon_ref=ck_doc["canon_ref"], cache_size=1,
                            cache_device=a.cache_device)        # features made where the evaluated ones were
    again = ds_check.predict(fresh, range(len(check)), resampler)
    diff = max(float(np.abs(again[n] - preds[n]).max()) for n in check)
    ok = diff < 1e-3
    print(f"{a.name} {model_tag}: reload check on {len(check)} ears, largest difference {diff:.2e} mm "
          f"{'OK' if ok else 'MISMATCH: the checkpoint is not the evaluated weights'}", flush=True)
    if not ok:
        ck.rename(ck.with_name(ck.name + ".BAD"))

    n_steps = a.epochs * epoch_steps
    res = {"schema": SCHEMA.name, "member": a.name, "model": model_tag, "fold": -1 if final else k,
           "recipe": recipe_of(a), "train_ears": train, "test_ears": test, "epochs": a.epochs,
           "steps_per_epoch": epoch_steps, "log": log,
           "test_mm": None if final else log[-1]["test_mm"], "prior_mm": log[-1]["prior_mm"],
           "per_ear_mm": errors(preds, ds) if test else {}, "snapshots": sorted(snaps),
           "seconds_per_epoch": t_train / a.epochs, "seconds_per_ear_step": t_train / max(1, n_steps),
           "reload_check": {"ears": check, "max_diff_mm": diff, "ok": ok}, "init": init,
           "code": provenance.code_version(), "finished": provenance.now()}
    (out / f"{model_tag}_results.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    a = parse(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    priors = load_priors(a.prior)
    write_member(a)
    if a.final:
        tags = ["final"]
    else:
        tags = [f"fold{k}" for k in range(folds.n_folds())] if a.all_folds else [f"fold{a.fold}"]
    results = [train_model(t, a, priors, device) for t in tags]
    for r in results:
        if r["test_mm"] is not None:
            print(f"{a.name} {r['model']}: test {r['test_mm']:.4f} mm (prior {r['prior_mm']:.4f}), "
                  f"{r['seconds_per_ear_step']:.2f} s per ear and step")
    return 0 if all(r["reload_check"]["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
