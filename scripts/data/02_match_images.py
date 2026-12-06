"""Match the 116 published depth images to HUTUBS subjects and sides, and check the projection.

    python scripts/data/02_match_images.py

Every mesh is rendered for both ears with pinna205.fantini.render_depth, the published reconstruction of the
script that produced the images. Each published image is assigned to the render it agrees with best (median
absolute depth difference on pixels that are valid in both). Four orientations of the published arrays are
tried first on a few images (as stored, flipped up-down, left-right, both); the best one is used throughout.
Writes derived/fantini/index_raw.json (image index -> subject, side, agreement) and
derived/fantini/projection.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import scipy.io as sio
import trimesh

from pinna205 import fantini
from pinna205.config import DERIVED_DIR, RAW_DIR
from pinna205.provenance import file_hash, record

FLIPS = {"as stored": lambda a: a, "up-down": lambda a: a[::-1], "left-right": lambda a: a[:, ::-1],
         "both": lambda a: a[::-1, ::-1]}


def main() -> int:
    zdir = RAW_DIR / "zenodo_12698286"
    images = sio.loadmat(zdir / "pinna_images.mat")["pinna_images"]
    published = np.where(images > 0, images, np.nan)
    meshes = sorted((RAW_DIR / "hutubs" / "meshes").glob("pp*.ply"))
    renders, keys = [], []
    for path in meshes:
        V = trimesh.load(path, process=False).vertices
        for side in ("left", "right"):
            renders.append(fantini.render_depth(V, side))
            keys.append((path.stem, side))
    renders = np.stack(renders)
    print(f"{len(renders)} renders from {len(meshes)} meshes", flush=True)

    def score(img, flip):
        a = FLIPS[flip](img)
        return np.array([fantini.compare_images(a, r)["median_abs_mm"] for r in renders])

    trial = {f: [np.nanmin(score(published[i], f)) for i in (0, 1, 58, 59)] for f in FLIPS}
    flip = min(trial, key=lambda f: np.nanmean(trial[f]))
    print("orientation trial (best median |d| in mm over four images):",
          {f: np.round(v, 3).tolist() for f, v in trial.items()}, "->", flip, flush=True)

    rows = []
    for i in range(len(published)):
        s = score(published[i], flip)
        order = np.argsort(s)
        best, second = order[0], order[1]
        # identical meshes give identical renders; the second-best distinct render measures the margin
        distinct = [k for k in order[1:] if not np.allclose(renders[k], renders[best], equal_nan=True)]
        stats = fantini.compare_images(FLIPS[flip](published[i]), renders[best])
        rows.append({"image": i, "subject": keys[best][0], "side": keys[best][1],
                     "candidates": [f"{keys[k][0]}_{keys[k][1]}" for k in order[:3]],
                     "median_abs_mm": round(float(s[best]), 4),
                     "margin_mm": round(float(s[distinct[0]] - s[best]), 4) if distinct else None,
                     "r": round(stats["r"], 5), "p95_abs_mm": round(stats["p95_abs_mm"], 4), "pixels": stats["n"]})
    out = DERIVED_DIR / "fantini"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index_raw.json").write_text(json.dumps(rows, indent=1))
    (out / "projection.json").write_text(json.dumps({"orientation": flip, "trial_median_abs_mm": trial,
                                                     "img_w": fantini.IMG_W, "img_h": fantini.IMG_H,
                                                     "u_lim": fantini.U_LIM, "v_lim": fantini.V_LIM}, indent=1))
    record("scripts/data/02_match_images.py",
           {"pinna_images.mat": file_hash(zdir / "pinna_images.mat"), "meshes": len(meshes)},
           {"index_raw": "derived/fantini/index_raw.json", "projection": "derived/fantini/projection.json"},
           {"orientation": flip})
    med = np.array([r["median_abs_mm"] for r in rows]); rr = np.array([r["r"] for r in rows])
    print(f"agreement: median |d| {np.median(med):.3f} mm (max {med.max():.3f}), r min {rr.min():.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
