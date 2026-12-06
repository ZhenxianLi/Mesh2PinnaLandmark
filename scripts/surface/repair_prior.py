"""Replace failed stage-A priors by the image-line prediction, with a threshold set on the training folds.

    python scripts/surface/repair_prior.py --image <image-line out-of-fold npz>
        [--prior CACHE_DIR/oof_prior.npz] [--out CACHE_DIR/oof_prior_repaired.npz] [--k-mad 5] [--unit ear]

Stage A and the image line are independent estimators. Where they disagree by more than tau, the stage-A fit
has failed and the image-line estimate takes its place. For the ears of fold k, tau is the median plus k-mad
median absolute deviations of the disagreement over the ears of the other folds (pinna205.deep.data.
repair_priors), so no ear of fold k and no label sets it; tau from all ears is recorded for the model trained
on all folds and for inference. With --unit ear a whole prior is replaced when its mean distance exceeds tau,
with --unit landmark single landmarks are. The members that use the prior are then trained on the output
(train_member.py --prior). Both inputs are out-of-fold io.save_preds files in the canonical frame; the labels
are read only to report afterwards whether the replaced priors were worse than the image line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, io
from pinna205.deep.data import PRIOR_FILE, repair_priors
from pinna205.earset import EarSet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, required=True, help="out-of-fold image-line predictions")
    ap.add_argument("--prior", type=Path, default=PRIOR_FILE)
    ap.add_argument("--out", type=Path, default=PRIOR_FILE.with_name("oof_prior_repaired.npz"))
    ap.add_argument("--k-mad", type=float, default=5.0)
    ap.add_argument("--unit", choices=["ear", "landmark"], default="ear")
    a = ap.parse_args()

    zp, zi = io.load_preds(a.prior), io.load_preds(a.image)
    image = dict(zip(zi["names"], zi["points"]))
    names = [n for n in zp["names"] if n in image]
    if len(names) < len(zp["names"]):
        print(f"REFUSING: the image line covers {len(names)} of the {len(zp['names'])} ears of the prior")
        return 1
    P = np.asarray(zp["points"], float)
    Q = np.stack([image[n] for n in names])
    r = repair_priors(names, P, Q, k_mad=a.k_mad, unit=a.unit)
    fold = np.asarray(zp["fold"])
    tau = np.array([r.tau.get(k, np.nan) for k in range(folds.n_folds())])
    io.save_preds(a.out, names, r.points, fold, replaced=r.replaced, disagreement=r.disagreement, tau_folds=tau,
                  tau_all=r.tau_all, k_mad=a.k_mad, unit=a.unit, source_prior=str(a.prior),
                  source_image=str(a.image))
    ear_fold = np.array([folds.fold_of_ear(n) for n in names])
    for k, t in r.tau.items():
        print(f"fold {k}: tau {t:.3f} mm, {int(r.replaced[ear_fold == k].sum())} {a.unit}s replaced")
    print(f"tau on all ears {r.tau_all:.3f} mm -> {a.out}")
    flagged = np.flatnonzero(r.replaced.any(axis=-1) if r.replaced.ndim == 2 else r.replaced)
    if len(flagged):
        labels = EarSet(ears=[names[i] for i in flagged]).landmarks()
        e_prior = np.linalg.norm(P[flagged] - labels, axis=-1).mean(-1)
        e_image = np.linalg.norm(Q[flagged] - labels, axis=-1).mean(-1)
        worse = int((e_prior > e_image).sum())
        print(f"{len(flagged)} ears touched; the prior was worse than the image line on {worse} of them")
        for i, ep, ei in zip(flagged, e_prior, e_image):
            print(f"  {names[i]}: prior {ep:.3f} mm, image line {ei:.3f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
