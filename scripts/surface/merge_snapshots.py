"""Average the snapshot weights of members from a fixed epoch on, and write their out-of-fold predictions.

    python scripts/surface/merge_snapshots.py <member> [<member> ...] [--from 50]

train_member.py stores, from --snap-from on, the weights and the test predictions of every evaluation. The
last epoch is not where a fold does best, but choosing an epoch by its test error would leak; averaging every
snapshot from an epoch fixed in advance is a rule that looks at no test error. The weights are averaged, which
gives one model per fold to ship, and the held-out ears of the fold are predicted again with the averaged
model, so the out-of-fold file describes exactly the model that is shipped. For comparison the script prints
the error of every snapshot, of the mean of the snapshot predictions and of the last epoch.

Writes in RUNS_DIR/surface/<member>/:
    fold<k>_avg.pt, final_avg.pt   averaged weights (the last epoch when a model has no snapshot from --from on)
    oof.npz                        out-of-fold predictions of the averaged models (io.save_preds)
    oof_last.npz                   out-of-fold predictions of the last epoch
    merge.json                     the rule and the errors
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from pinna205 import folds, io, provenance
from pinna205.deep import registry
from pinna205.deep.data import EarTensorSet, fit_resampler, load_priors
from pinna205.deep.model import (LandmarkDiffusionNet, average_states, load_checkpoint, load_snapshots,
                                 save_checkpoint)
from pinna205.earset import EarSet


def averaged(directory, tag: str, first: int) -> tuple[dict, object, str]:
    """(state, canonical reference, description) of the model `tag` averaged from epoch `first` on."""
    snap_file = directory / f"{tag}_snaps.pt"
    if snap_file.exists():
        snaps, ref = load_snapshots(snap_file)
        epochs = [e for e in sorted(snaps) if e >= first]
        if epochs:
            return (average_states([snaps[e] for e in epochs]), ref,
                    f"average of the weights of epochs {', '.join(map(str, epochs))}")
    ck = load_checkpoint(directory / f"{tag}.pt")
    return ck["state"], ck.get("canon_ref"), f"last epoch ({ck.get('epoch')})"


def mean_error(preds: dict, labels: dict) -> float:
    return float(np.mean([np.linalg.norm(preds[n] - labels[n], axis=1).mean() for n in preds]))


def merge(name: str, first: int, device) -> dict:
    d = registry.member_dir(name)
    meta = json.loads((d / "member.json").read_text())
    recipe = meta["recipe"]
    cfg = registry.model_config(recipe)
    priors = load_priors(meta["prior"])
    oof, last, fold_of, report = {}, {}, {}, {"rule": f"weights averaged from epoch {first}", "folds": {}}
    for k in range(folds.n_folds()):
        tag = f"fold{k}"
        if not (d / f"{tag}.pt").exists():
            continue
        res = json.loads((d / f"{tag}_results.json").read_text())
        state, ref, how = averaged(d, tag, first)
        save_checkpoint(d / f"{tag}_avg.pt", state, ref, averaged=how)
        with folds.guard(k):
            resampler = fit_resampler(recipe["resample"], res["train_ears"])
        test = res["test_ears"]
        ds = EarTensorSet(test, priors, device, k_eig=cfg.k_eig, prior_sigma=cfg.prior_sigma,
                          use_prior=cfg.uses_prior, canon_ref=ref, cache_size=1)
        net = LandmarkDiffusionNet(cfg).to(device)
        net.load_state_dict(state)
        pred = ds.predict(net, range(len(test)), resampler)
        oof.update(pred)
        lp = io.load_preds(d / f"{tag}_preds.npz")
        last.update(zip(lp["names"], lp["points"]))
        fold_of.update({n: k for n in test})
        labels = {e.ear: e.landmarks for e in EarSet(ears=test)}
        snaps = {}
        for p in sorted((d / "snapshots").glob(f"{tag}_e*.npz")):
            z = io.load_preds(p)
            snaps[int(p.stem.split("_e")[-1])] = dict(zip(z["names"], z["points"]))
        row = {"weights": how, "averaged_mm": mean_error(pred, labels),
               "last_mm": mean_error({n: last[n] for n in test}, labels),
               "snapshots_mm": {e: mean_error(s, labels) for e, s in snaps.items()}}
        kept = [s for e, s in snaps.items() if e >= first]
        if kept:
            row["mean_of_snapshot_predictions_mm"] = mean_error({n: np.mean([s[n] for s in kept], axis=0)
                                                                 for n in test}, labels)
        report["folds"][k] = row
        print(f"{name} {tag}: {len(test)} ears; averaged weights {row['averaged_mm']:.4f} mm, last epoch "
              f"{row['last_mm']:.4f}" + (f", mean of snapshot predictions "
                                         f"{row['mean_of_snapshot_predictions_mm']:.4f}" if kept else "")
              + "; per snapshot " + "  ".join(f"{e}:{v:.4f}" for e, v in row["snapshots_mm"].items()),
              flush=True)
    if (d / "final.pt").exists():
        state, ref, how = averaged(d, "final", first)
        save_checkpoint(d / "final_avg.pt", state, ref, averaged=how)
        report["final"] = how
        print(f"{name} final: {how}")
    if oof:
        names = [e for e in folds.ears() if e in oof]
        fold = [fold_of[n] for n in names]
        io.save_preds(d / "oof.npz", names, np.stack([oof[n] for n in names]), fold)
        io.save_preds(d / "oof_last.npz", names, np.stack([last[n] for n in names]), fold)
        missing = len(folds.ears()) - len(names)
        report.update(ears=len(names), complete=missing == 0)
        print(f"{name}: out-of-fold predictions of {len(names)} ears -> {d / 'oof.npz'}"
              + (f" ({missing} ears not covered)" if missing else ""))
    (d / "merge.json").write_text(json.dumps({**report, "from_epoch": first, "code": provenance.code_version(),
                                              "time": provenance.now()}, indent=1))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("members", nargs="+")
    ap.add_argument("--from", dest="first", type=int, default=registry.RECIPE["snap_from"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    for name in a.members:
        merge(name, a.first, torch.device(a.device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
