"""Per-ear similarity transforms of the canonical pose, from the out-of-fold first-stage predictions.

    python scripts/image/canonical_pose.py [--first first]

Even in the canonical frame of the ear cache, ears differ in orientation and size; moving every ear onto a
common reference shape before rendering spares the canonical-pose networks from learning that variation. The
pose of an ear comes from its first-stage prediction (the combined crop-pose groups,
RUNS_DIR/image/combined/<first>/oof.npz), never from its label. For held-out fold k the reference is the
Procrustes mean of the first-stage predictions of the training ears of fold k, built under folds.guard(k), and
every ear, training or held out, is moved onto it, so the canonical models of fold k train and predict in one
pose. The model trained on all ears uses the mean over all ears, as inference does. One round only: the poses
are not re-estimated from the canonical-pose groups. Writes RUNS_DIR/image/canonical/transforms.npz.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from pinna205 import folds, io
from pinna205.image import render
from pinna205.image.ssm2d import reference_shape, similarity
from pinna205.image.train import RUNS, TRANSFORMS_FILE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", default="first", help="name of the first-stage combination")
    a = ap.parse_args()

    src = RUNS / "combined" / a.first / "oof.npz"
    d = io.load_preds(src)
    names, P = list(d["names"]), d["points"]
    fold = np.array([folds.fold_of_ear(e) for e in names])
    sets, refs, sizes = [], [], []
    for k in sorted(set(fold.tolist())):
        if (fold != k).sum() < 2:
            raise SystemExit(f"fold {k}: fewer than two training ears have a first-stage prediction")
        with folds.guard(k):
            refs.append(reference_shape(P[fold != k]))
        sets.append(render.pose_set("canonical", k))
        sizes.append(int((fold != k).sum()))
    refs.append(reference_shape(P))
    sets.append(render.pose_set("canonical"))
    sizes.append(len(P))

    S = np.zeros((len(sets), len(names)))
    R = np.zeros((len(sets), len(names), 3, 3))
    T = np.zeros((len(sets), len(names), 3))
    for s, ref in enumerate(refs):
        for i, p in enumerate(P):
            t = similarity(p, ref)
            S[s, i], R[s, i], T[s, i] = t.scale, t.rotation, t.translation
        angle = np.degrees(np.arccos(np.clip((np.trace(R[s], axis1=1, axis2=2) - 1) / 2, -1, 1)))
        print(f"{sets[s]}: reference from {sizes[s]} ears; rotation median {np.median(angle):.2f} deg, max "
              f"{angle.max():.2f}; scale median {np.median(S[s]):.3f}, range {S[s].min():.3f}-{S[s].max():.3f}",
              flush=True)
    TRANSFORMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TRANSFORMS_FILE, names=np.asarray(names), sets=np.asarray(sets), reference=np.stack(refs), scale=S,
             rotation=R, translation=T, source=str(src))
    print(f"written {TRANSFORMS_FILE}: {len(names)} ears, {len(sets)} pose sets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
