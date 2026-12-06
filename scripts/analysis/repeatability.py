"""Repeatability of the labels (Table 3 of the paper): the second annotations of identical images in the
published data against the first, and the estimator on the same pinnae.

    python scripts/analysis/repeatability.py [--out RUNS_DIR/analysis/repeat.json]
        [--pp01-prediction DIR] [--labels DERIVED/landmarks/all.npz]

Three pinnae were annotated twice on the same depth images (experiments/REGISTRY.md): pp88 left and right are
second annotations of pp22, pp96 right of pp01 (the FABIAN head; the meshes of each pair are identical). Both
annotations are lifted to 3D by the same procedure, so their distance measures the placement of the points by
the annotators, not a second reading of the ear. Reported per pair: the mean 3D distance, its components along
and across the contour of the first annotation, per contour, and the distance in the published image (pixels
of about 0.5 mm). The estimator on the same pinnae: the out-of-fold error of the fused estimator and of its
parts on pp22 (fold 4 models), and, when --pp01-prediction gives the CSV files written by scripts/predict.py
for the pp01 head, the error of the delivered estimator on pp01 right, an ear outside the benchmark that no
model has seen. Reads RUNS_DIR and the lifted labels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pinna205 import crop, io, landmarks, metric, report
from pinna205.config import DERIVED_DIR, RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

PAIRS = (("pp22_left", "pp88_left"), ("pp22_right", "pp88_right"), ("pp01_right", "pp96_right"))
SYSTEMS = {"fused": "assembly/oof.npz", "surface": "surface/ensemble/oof_none.npz",
           "image": "image/combined/adopted/oof.npz", "stage_a": "stage_a/default/oof_chosen.npz"}
PX_MM = 0.5


def split(ref, other) -> dict:
    """Mean distance, along and across (tangents of `ref`), per contour, of one ear (n_landmarks, 3) each."""
    d = metric.distances(other[None], ref[None])[0]
    along, across = metric.along_across(other[None], ref[None])
    T = SCHEMA.tangents(ref)
    a2 = np.sum((other - ref) * T, axis=-1) ** 2
    out = {"mean_mm": float(d.mean()), "along_mm": float(along.mean()), "across_mm": float(across.mean()),
           "along_share_of_squared_error": float(a2.sum() / (d ** 2).sum()), "max_mm": float(d.max()),
           "contours": {c.name: float(d[c.start:c.stop].mean()) for c in SCHEMA.contours}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "repeat.json")
    ap.add_argument("--labels", type=Path, default=DERIVED_DIR / "landmarks" / "all.npz")
    ap.add_argument("--pp01-prediction", type=Path, default=None,
                    help="directory with pp01_left.csv and pp01_right.csv from scripts/predict.py")
    a = ap.parse_args()

    inputs = {"labels": a.labels}
    z = np.load(a.labels, allow_pickle=False)
    if str(z["schema"]) != SCHEMA.name:
        raise SystemExit(f"{a.labels}: schema {z['schema']}")
    names = [str(n) for n in z["names"]]
    pts = dict(zip(names, z["points"]))
    pix = dict(zip(names, z["pixel"]))
    pairs = {}
    for first, second in PAIRS:
        s = split(pts[first], pts[second])
        s["reverse_tangents"] = {k: v for k, v in split(pts[second], pts[first]).items() if k.endswith("_mm")}
        s["pixel_distance_px"] = float(np.linalg.norm(pix[first] - pix[second], axis=-1).mean())
        s["pixel_distance_mm"] = PX_MM * s["pixel_distance_px"]
        pairs[f"{first}/{second}"] = s
        print(f"  {first} vs {second}: {s['mean_mm']:.3f} mm (along {s['along_mm']:.3f}, across {s['across_mm']:.3f}; "
              f"image {s['pixel_distance_px']:.2f} px)", flush=True)
    mean = {k: float(np.mean([p[k] for p in pairs.values()])) for k in ("mean_mm", "along_mm", "across_mm")}

    # the estimator on pp22, out of fold
    es = EarSet(ears=["pp22_left", "pp22_right"])
    G = {e.ear: e.landmarks for e in es}
    estimator = {}
    for key, rel in SYSTEMS.items():
        path = RUNS_DIR / rel
        inputs[key] = path
        d = io.load_preds(path)
        pred = dict(zip(d["names"], d["points"]))
        estimator[key] = {e: split(G[e], pred[e]) for e in G}
    # the delivered estimator on pp01 (outside the benchmark)
    pp01 = None
    if a.pp01_prediction:
        rows = {}
        for side in ("right", "left"):
            f = a.pp01_prediction / f"pp01_{side}.csv"
            inputs[f"pp01_{side}_prediction"] = f
            pred = landmarks.read_csv(f)
            truth = io.load_label(f"pp01_{side}")
            if side == "right":
                pred, truth = crop.mirror_points(pred), crop.mirror_points(truth)
            rows[f"pp01_{side}"] = split(truth, pred)
            print(f"  delivered estimator on pp01 {side}: {rows[f'pp01_{side}']['mean_mm']:.3f} mm", flush=True)
        pp01 = {"note": "model trained on all 110 benchmark ears; pp01 is not among them", **rows}
    same_ears = {"pp22_left": estimator["fused"]["pp22_left"], "pp22_right": estimator["fused"]["pp22_right"]}
    if pp01:
        same_ears["pp01_right"] = pp01["pp01_right"]
    est_mean = {k: float(np.mean([v[k] for v in same_ears.values()])) for k in ("mean_mm", "along_mm", "across_mm")}
    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0],
           "pairs": pairs, "mean_over_pairs": mean, "n_pairs": len(pairs),
           "estimator_pp22_out_of_fold": estimator, "estimator_pp01_delivered": pp01,
           "estimator_same_pinnae": {"ears": list(same_ears), "mean_over_ears": est_mean, "per_ear": same_ears},
           "provenance": report.provenance_record("scripts/analysis/repeatability.py", inputs)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
