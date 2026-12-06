"""Check the delivered estimator before it is released.

    python scripts/verify_package.py [--model-dir MODEL_DIR] [--subject pp02] [--device cpu]

Checks: every bundle is of SCHEMA; on one head of the benchmark the estimator returns two finite
(n_landmarks, 3) arrays, the left ear at y > 0 and the right ear at y < 0; a second run gives the same points
(within 1e-3 mm); every ear went through the fusion. The distance to the labels of that head is printed as a
sanity check only: the delivered models were trained on every subject, so it is an in-sample number.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import crop, io
from pinna205.config import MODEL_DIR
from pinna205.schema import SCHEMA
from pinna205.system import LandmarkExtractor


def bundle_schemas(model_dir: Path) -> dict[str, str]:
    out = {"stage_a": "", "image": "", "surface": "", "assembly": ""}
    for name in ("stage_a", "image"):
        for f in sorted((model_dir / name).glob("*.npz")):
            with np.load(f) as d:
                if "schema" in d:
                    out[name] = str(d["schema"])
                    break
    cfg = model_dir / "surface" / "config.json"
    if cfg.exists():
        out["surface"] = json.loads(cfg.read_text()).get("schema", "")
    if (model_dir / "assembly.npz").exists():
        with np.load(model_dir / "assembly.npz") as d:
            out["assembly"] = str(d["schema"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--subject", default="pp02")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    failures = []
    schemas = bundle_schemas(a.model_dir)
    for name, s in schemas.items():
        if s != SCHEMA.name:
            failures.append(f"bundle {name}: schema {s or 'missing'}, expected {SCHEMA.name}")
    x = LandmarkExtractor(a.model_dir, device=a.device)
    head = io.load_head(a.subject)
    used = {}
    runs = []
    for _ in range(2):
        out = {}
        for side in ("left", "right"):
            X, report = x.predict_ear(crop.extract_ear(head, side))
            used[side] = report.get("used")
            out[side] = crop.mirror_points(X) if side == "right" else X
        runs.append(out)
    for side in ("left", "right"):
        X = runs[0][side]
        if X.shape != (SCHEMA.n_landmarks, 3) or not np.isfinite(X).all():
            failures.append(f"{side}: shape {X.shape} or non-finite values")
            continue
        if (np.median(X[:, 1]) > 0) != (side == "left"):
            failures.append(f"{side}: the points lie on the wrong side of the head")
        if np.abs(runs[1][side] - X).max() > 1e-3:
            failures.append(f"{side}: a second run differs by {np.abs(runs[1][side] - X).max():.2e} mm")
        if used[side] != "fusion":
            failures.append(f"{side}: the estimate came from {used[side]}, not from the fusion")
        e = np.linalg.norm(X - io.load_label(f"{a.subject}_{side}"), axis=1).mean()
        print(f"{a.subject} {side}: {used[side]}, in-sample distance to the labels {e:.3f} mm")
    print("bundles:", schemas)
    for f in failures:
        print("FAIL", f)
    print("package verified" if not failures else f"{len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
