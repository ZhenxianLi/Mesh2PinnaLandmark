"""Meshes of the study ears with the pinna moved by the out-of-fold error of the estimator.

    python scripts/acoustic/bem_warp.py [--ears EAR ...] [--preds PATH]

For every study ear (RUNS_DIR/acoustic/study_ears.json unless --ears), the out-of-fold prediction (--preds,
default RUNS_DIR/assembly/oof.npz; canonical frame, mapped back to the head frame) minus the label is split
into its components along and across the true contours, and the base mesh of bem_prep.py is moved by the
field of the full error and of each component (pinna205.acoustic.warp, same deformer for all). Writes
RUNS_DIR/acoustic/meshes/<ear>/{full,across,along}.npz (vertices; the faces are those of base.npz),
landmarks.npz (label and prediction in the head frame) and warp.json: the mean landmark error and its
components, the share of the landmark displacement the surface receives at the landmarks, and per variant the
largest vertex shift, the range of the face-area ratio and the number of faces turned over. A variant with a
face turned over is not written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import crop, io
from pinna205.acoustic import mesh, warp
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"
PREDS = RUNS_DIR / "assembly" / "oof.npz"


def head_frame_prediction(preds: dict, ear: str) -> np.ndarray:
    P = preds["points"][list(preds["names"]).index(ear)]
    return crop.mirror_points(P) if ear.endswith("_right") else np.asarray(P, float)


def mean_norm(v) -> float:
    return float(np.linalg.norm(v, axis=1).mean())


def warp_ear(ear: str, pred: np.ndarray) -> dict:
    d = OUT / "meshes" / ear
    bem = mesh.BemMesh.load(d / "base.npz")
    gt = io.load_label(ear)
    full, across, along = warp.split(gt, pred)
    report = {"ear": ear, "error_mm": mean_norm(full), "across_mm": mean_norm(across), "along_mm": mean_norm(along),
              "along_share_of_squared_error": float((along ** 2).sum() / (full ** 2).sum()),
              "fidelity_full": warp.fidelity(gt, full), "variants": {}}
    for name, disp in (("full", full), ("across", across), ("along", along)):
        V = warp.warp(bem.vertices, gt, disp)
        q = warp.quality(bem.vertices, V, bem.faces)
        q["landmark_rms_mm"] = float(np.sqrt(np.mean((disp ** 2).sum(1))))
        q["surface_rms_at_landmarks_mm"] = float(np.sqrt(np.mean((warp.field(gt, gt, disp) ** 2).sum(1))))
        q["source_area_mm2"] = bem.canal_area(V)
        report["variants"][name] = q
        if q["flipped_faces"]:
            print(f"{ear} {name}: {q['flipped_faces']} faces turned over, variant not written", flush=True)
            continue
        np.savez_compressed(d / f"{name}.npz", vertices=V)
    np.savez_compressed(d / "landmarks.npz", label=gt, prediction=pred)
    (d / "warp.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ears", nargs="+", default=None)
    ap.add_argument("--preds", type=Path, default=PREDS)
    a = ap.parse_args()
    ears = a.ears or [r["ear"] for r in json.loads((OUT / "study_ears.json").read_text())["ears"]]
    preds = io.load_preds(a.preds)
    missing = [e for e in ears if not (OUT / "meshes" / e / "base.npz").exists()]
    for ear in ears:
        if ear in missing:
            print(f"{ear}: no base mesh (bem_prep.py), skipped", flush=True)
            continue
        r = warp_ear(ear, head_frame_prediction(preds, ear))
        v = r["variants"]
        print(f"{ear}: error {r['error_mm']:.2f} mm (across {r['across_mm']:.2f}, along {r['along_mm']:.2f}), "
              f"fidelity {r['fidelity_full']:.2f}; max shift full {v['full']['max_shift_mm']:.2f} mm, "
              f"turned faces {[v[k]['flipped_faces'] for k in v]}", flush=True)
    if missing:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
