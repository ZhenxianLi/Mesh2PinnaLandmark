"""Check the coordinate frame of the HUTUBS meshes against the convention of the code.

    python scripts/data/04_check_frame.py

Convention: millimetres (the meshes are in metres and are scaled on loading), x towards the nose, y towards the
left ear, z up, origin between the ear canals. Checks per head:
  nose     in the midsagittal slab the face protrudes beyond the cheeks much more than the back of the head
           beyond its sides; the side where it does is +x
  canal    the centroid of the concha landmarks of each ear lies close to the y axis (x and z near 0)
  tragus   the tragus landmark (Fantini index 69) lies on the nose side of the outer-helix centroid
  sides    left-ear landmarks have y > 0 and right-ear landmarks y < 0
Writes derived/frame_check.json and fails if a check fails for any head.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import trimesh

from pinna205.config import DERIVED_DIR, RAW_DIR
from pinna205.provenance import record
from pinna205.schema import SCHEMA

TRAGUS = SCHEMA.point("tragus")


def nose_sign(V_mm: np.ndarray) -> tuple[int, float, float]:
    """+1 if the face is at +x. Returns the sign and the two protrusions (mm)."""
    band = (V_mm[:, 2] > -80) & (V_mm[:, 2] < 0)
    mid = band & (np.abs(V_mm[:, 1]) < 10)
    lat = band & (np.abs(V_mm[:, 1]) > 25) & (np.abs(V_mm[:, 1]) < 35)
    front = V_mm[mid, 0].max() - V_mm[lat, 0].max()      # protrusion beyond the cheeks if +x is the face
    back = V_mm[lat, 0].min() - V_mm[mid, 0].min()       # protrusion beyond the sides if -x is the face
    return (1 if front > back else -1), float(front), float(back)


def main() -> int:
    lm = np.load(DERIVED_DIR / "landmarks" / "all.npz")
    names, P = [str(n) for n in lm["names"]], lm["points"]
    concha, outer = SCHEMA.contour("concha"), SCHEMA.contour("outer_helix")
    heads = sorted({n.rsplit("_", 1)[0] for n in names}, key=lambda s: int(s[2:]))
    rows, failures = {}, []
    for subject in heads:
        V = trimesh.load(RAW_DIR / "hutubs" / "meshes" / f"{subject}.ply", process=False).vertices * 1000.0
        sign, front, back = nose_sign(V)
        row = {"nose_sign": sign, "front_protrusion_mm": round(front, 1), "back_protrusion_mm": round(back, 1)}
        for side in ("left", "right"):
            X = P[names.index(f"{subject}_{side}")]
            c = X[concha.start:concha.stop].mean(0)
            row[f"{side}_concha_centroid_mm"] = c.round(2).tolist()
            row[f"{side}_tragus_ahead_mm"] = round(float(sign * (X[TRAGUS, 0] - X[outer.start:outer.stop, 0].mean())), 2)
            row[f"{side}_y_sign_ok"] = bool((X[:, 1] > 0).all() if side == "left" else (X[:, 1] < 0).all())
        ok = (sign == 1 and row["left_y_sign_ok"] and row["right_y_sign_ok"]
              and row["left_tragus_ahead_mm"] > 0 and row["right_tragus_ahead_mm"] > 0
              and all(np.hypot(row[f"{s}_concha_centroid_mm"][0], row[f"{s}_concha_centroid_mm"][2]) < 20
                      for s in ("left", "right")))
        row["ok"] = bool(ok)
        if not ok:
            failures.append(subject)
        rows[subject] = row
    cx = np.array([[rows[s][f"{d}_concha_centroid_mm"][k] for d in ("left", "right")] for s in heads for k in (0, 2)])
    summary = {"heads": len(heads), "failures": failures,
               "nose_at_plus_x": int(sum(rows[s]["nose_sign"] == 1 for s in heads)),
               "concha_centroid_abs_mm_median": round(float(np.median(np.abs(cx))), 2),
               "concha_centroid_abs_mm_max": round(float(np.abs(cx).max()), 2)}
    (DERIVED_DIR / "frame_check.json").write_text(json.dumps({"summary": summary, "heads": rows}, indent=1))
    record("scripts/data/04_check_frame.py", {"landmarks": "derived/landmarks/all.npz"},
           {"frame_check": "derived/frame_check.json"}, summary)
    print(json.dumps(summary, indent=1))
    for s in heads[:3] + failures[:5]:
        print(s, {k: v for k, v in rows[s].items() if "centroid" in k or "protrusion" in k})
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
