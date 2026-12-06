"""Lift the published landmarks onto the HUTUBS meshes.

    python scripts/data/03_lift_landmarks.py

A published landmark is a position on the lateral depth image, (column, row), 1-based and continuous, with the
depth of the nearest pixel. With the image geometry of pinna205.fantini this is a 3D point in the mesh frame,
which lies close to, but not exactly on, the scanned surface because the depth is read at the nearest pixel.
The 3D label is the closest point of the mesh surface to it; the distance moved is reported as the lifting
residual. For diagnosis the first intersection of the viewing ray with the mesh is stored as well: at the edge
of an overhanging rim the ray can fall on the surface behind, which the published depth does not.

Image order (checked by scripts/data/02_match_images.py): the 58 subjects in numerical order, left ears first.
Two meshes occur twice (pp96 = pp01, the FABIAN head; pp88 = pp22); their images were annotated twice, except
pp96 left, which is a copy. Writes derived/landmarks/<subject>_<side>.csv (mm, mesh frame), all.npz,
lift_report.json and derived/exclusions.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import scipy.io as sio
import trimesh

from pinna205 import fantini
from pinna205.config import DERIVED_DIR, RAW_DIR
from pinna205.landmarks import ear_name, write_csv
from pinna205.provenance import file_hash, record
from pinna205.schema import SCHEMA

EXCLUDED = {"pp01": "FABIAN head and torso simulator", "pp96": "FABIAN, repeated measurement of pp01",
            "pp88": "repeated measurement of pp22; identical mesh"}
REPEATS = [["pp22", "pp88"], ["pp01", "pp96"]]
COPIED = ["pp96_left"]


def main() -> int:
    zdir = RAW_DIR / "zenodo_12698286"
    L = sio.loadmat(zdir / "landmarks.mat")["landmarks"]
    inventory = json.loads((DERIVED_DIR / "hutubs" / "inventory.json").read_text())
    subjects = sorted(inventory, key=lambda s: int(s[2:]))
    if L.shape != (2 * len(subjects), SCHEMA.n_landmarks, 3):
        raise ValueError(f"landmarks {L.shape} do not match {len(subjects)} subjects")
    out = DERIVED_DIR / "landmarks"
    out.mkdir(parents=True, exist_ok=True)
    n = len(L)
    names = []
    points = np.full((n, SCHEMA.n_landmarks, 3), np.nan)
    published = np.full_like(points, np.nan)
    residual = np.full((n, SCHEMA.n_landmarks), np.nan)
    ray_depth = np.full_like(residual, np.nan)
    mesh, current = None, None
    for i in range(n):
        subject, side = subjects[i % len(subjects)], ("left" if i < len(subjects) else "right")
        if subject != current:
            mesh = trimesh.load(RAW_DIR / "hutubs" / "meshes" / f"{subject}.ply", process=False)
            current = subject
        x, z = fantini.pixel_to_xz(L[i, :, 0], L[i, :, 1])
        pub = np.c_[x, fantini.side_sign(side) * L[i, :, 2], z]
        with np.errstate(invalid="ignore", divide="ignore"):
            q, d, _ = trimesh.proximity.closest_point(mesh, pub)
        if not np.isfinite(q).all():
            raise RuntimeError(f"{subject}_{side}: closest point failed")
        points[i], published[i], residual[i] = q * 1000.0, pub * 1000.0, d * 1000.0
        ray_depth[i] = np.abs(fantini.lift(mesh, L[i, :, 0], L[i, :, 1], side)[:, 1]) * 1000.0
        names.append(ear_name(subject, side))
        write_csv(out / f"{names[-1]}.csv", points[i])
    np.savez_compressed(out / "all.npz", names=np.array(names), points=points, published=published,
                        pixel=L[:, :, :2], residual_mm=residual, ray_depth_mm=ray_depth, schema=SCHEMA.name)
    ids = SCHEMA.contour_ids()
    gap = np.abs(np.abs(points[:, :, 1]) - ray_depth)
    report = {"definition": "closest surface point to the published 3D landmark",
              "overall": {"median_mm": float(np.median(residual)), "p95_mm": float(np.percentile(residual, 95)),
                          "max_mm": float(residual.max()), "share_over_1mm": float((residual > 1).mean())},
              "contours": {}, "ears": {}}
    for k, c in enumerate(SCHEMA.contours):
        r = residual[:, ids == k]
        report["contours"][c.name] = {"median_mm": round(float(np.median(r)), 4),
                                      "p95_mm": round(float(np.percentile(r, 95)), 4),
                                      "max_mm": round(float(r.max()), 3), "over_1mm": int((r > 1).sum()),
                                      "ray_hit_off_by_2mm": int((gap[:, ids == k] > 2).sum())}
    for i, name in enumerate(names):
        report["ears"][name] = {"max_mm": round(float(residual[i].max()), 3), "over_1mm": int((residual[i] > 1).sum())}
    (out / "lift_report.json").write_text(json.dumps(report, indent=1))
    (DERIVED_DIR / "exclusions.json").write_text(json.dumps({"excluded": EXCLUDED, "repeats": REPEATS,
                                                             "copied_annotation": COPIED}, indent=1))
    record("scripts/data/03_lift_landmarks.py", {"landmarks.mat": file_hash(zdir / "landmarks.mat")},
           {"landmarks": f"derived/landmarks ({len(names)} ears)", "exclusions": "derived/exclusions.json"},
           report["overall"])
    o = report["overall"]
    print(f"{n} ears lifted; residual median {o['median_mm']:.3f} mm, p95 {o['p95_mm']:.3f} mm, "
          f"max {o['max_mm']:.2f} mm, over 1 mm {100 * o['share_over_1mm']:.2f}%")
    for name, s in report["contours"].items():
        print(f"  {name:20s} median {s['median_mm']:.3f} p95 {s['p95_mm']:.3f} max {s['max_mm']:.2f} mm, "
              f"over 1 mm {s['over_1mm']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
