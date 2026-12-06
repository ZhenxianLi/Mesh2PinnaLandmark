"""Descriptive statistics of the benchmark landmarks and the crop box derived from them.

    python scripts/data/07_inventory.py

  spacing      coefficient of variation of the distances between consecutive landmarks, per contour
  symmetry     left ear against the mirrored right ear of the same subject, after rigid alignment (RMS, mm)
  repeats      the images annotated twice (identical meshes): 3D distance between the two annotations, split
               into the components along and across the contour
  spacing_2d   the same in the plane of the published images, and the agreement of the relative spacing
               profile between two halves of the ears (a profile shared by all ears comes from the template
               the annotators moved onto each image)
  box          crop box in the canonical frame (right ears mirrored): the window of the published depth images
               widened by MARGIN_MM, and |y| from Y_RANGE; it does not depend on the landmarks, which only
               serve to check that every landmark lies inside it
Writes derived/inventory.json and pinna205/assets/roi.json (the crop box, part of the repository).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from pinna205 import fantini, folds
from pinna205.config import DERIVED_DIR, REPO_ROOT
from pinna205.provenance import code_version, file_hash, now, record, write_repo_json
from pinna205.schema import SCHEMA

MARGIN_MM = 10.0
Y_RANGE = (30.0, 130.0)


def kabsch(A, B):
    """Rotation R and translation t minimising |A @ R.T + t - B|."""
    a, b = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - a).T @ (B - b))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, b - a @ R.T


def main() -> int:
    lm = np.load(DERIVED_DIR / "landmarks" / "all.npz")
    names = [str(n) for n in lm["names"]]
    P = dict(zip(names, lm["points"]))
    exclusions = json.loads((DERIVED_DIR / "exclusions.json").read_text())
    ears = folds.ears()
    D = SCHEMA.mirror()
    canon = {e: (P[e] if e.endswith("_left") else P[e] @ D) for e in ears}
    out = {"generated": now(), "code": code_version(), "ears": len(ears)}

    out["spacing_cv"] = {}
    for c in SCHEMA.contours:
        cv = [np.std(s) / np.mean(s) for s in
              (np.linalg.norm(np.diff(canon[e][c.start:c.stop], axis=0), axis=1) for e in ears)]
        out["spacing_cv"][c.name] = {"median": round(float(np.median(cv)), 4), "p90": round(float(np.percentile(cv, 90)), 4)}

    rms = []
    for s in folds.subjects():
        A, B = canon[f"{s}_right"], canon[f"{s}_left"]
        R, t = kabsch(A, B)
        rms.append(float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1)))))
    out["left_right_rms_mm"] = {"median": round(float(np.median(rms)), 3), "p90": round(float(np.percentile(rms, 90)), 3)}

    out["repeats"] = {}
    for a, b in exclusions["repeats"]:
        for side in ("left", "right"):
            if f"{b}_{side}" in exclusions.get("copied_annotation", []):
                continue
            X, Y = P[f"{a}_{side}"], P[f"{b}_{side}"]
            T = SCHEMA.tangents(0.5 * (X + Y))
            d = Y - X
            along = np.abs(np.sum(d * T, axis=1))
            across = np.linalg.norm(d - np.sum(d * T, axis=1, keepdims=True) * T, axis=1)
            row = {"mean_mm": round(float(np.linalg.norm(d, axis=1).mean()), 3),
                   "along_mm": round(float(along.mean()), 3), "across_mm": round(float(across.mean()), 3)}
            for c in SCHEMA.contours:
                row[c.name] = round(float(np.linalg.norm(d[c.start:c.stop], axis=1).mean()), 3)
            out["repeats"][f"{a}/{b} {side}"] = row

    pix = dict(zip(names, lm["pixel"]))
    out["spacing_2d"] = {}
    for c in SCHEMA.contours:
        s2 = np.stack([np.linalg.norm(np.diff(pix[e][c.start:c.stop] * [fantini.DU, fantini.DV], axis=0), axis=1)
                       for e in ears]) * 1000.0
        rel = s2 / s2.mean(1, keepdims=True)
        out["spacing_2d"][c.name] = {"mean_mm": round(float(s2.mean()), 3),
                                     "cv_median": round(float(np.median(s2.std(1) / s2.mean(1))), 4),
                                     "profile_split_half_r": round(float(np.corrcoef(rel[::2].mean(0), rel[1::2].mean(0))[0, 1]), 3)}

    lower = np.array([-fantini.U_LIM[1] * 1000 - MARGIN_MM, Y_RANGE[0], fantini.V_LIM[0] * 1000 - MARGIN_MM])
    upper = np.array([-fantini.U_LIM[0] * 1000 + MARGIN_MM, Y_RANGE[1], fantini.V_LIM[1] * 1000 + MARGIN_MM])
    X = np.stack([canon[e] for e in ears]).reshape(-1, 3)
    out["box"] = {"lower_mm": lower.round(2).tolist(), "upper_mm": upper.round(2).tolist(),
                  "landmark_min_mm": X.min(0).round(2).tolist(), "landmark_max_mm": X.max(0).round(2).tolist(),
                  "smallest_margin_mm": round(float(min((X.min(0) - lower).min(), (upper - X.max(0)).min())), 2)}
    (DERIVED_DIR / "inventory.json").write_text(json.dumps(out, indent=1))
    roi = {"about": "crop box of an ear in the canonical frame (mm; right ears mirrored in y): the window of the "
                    "published depth images, x in [-40, 30] and z in [-37.5, 42.5], widened by the margin, "
                    "with y between the two values of y_range",
           "generated_by": "scripts/data/07_inventory.py", "generated": now(), "code": code_version(),
           "schema": SCHEMA.name, "margin_mm": MARGIN_MM, "y_range_mm": list(Y_RANGE),
           "lower_mm": out["box"]["lower_mm"], "upper_mm": out["box"]["upper_mm"],
           "smallest_landmark_margin_mm": out["box"]["smallest_margin_mm"]}
    assets = REPO_ROOT / "pinna205" / "assets"
    assets.mkdir(exist_ok=True)
    write_repo_json(assets / "roi.json", roi)
    record("scripts/data/07_inventory.py", {"landmarks": file_hash(DERIVED_DIR / "landmarks" / "all.npz"),
                                            "folds": file_hash(REPO_ROOT / "folds" / "subject_folds.json")},
           {"inventory": "derived/inventory.json", "roi": "pinna205/assets/roi.json"})
    print(json.dumps({k: v for k, v in out.items() if k not in ("generated", "code")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
