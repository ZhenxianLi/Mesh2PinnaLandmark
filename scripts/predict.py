"""Landmarks of the ears of head meshes with the delivered estimator.

    python scripts/predict.py MESH [MESH ...] [--out DIR] [--model-dir MODEL_DIR] [--units auto|m|mm]
        [--labels-dir DIR] [--device cpu]

Each mesh must be in the frame of the benchmark: x towards the nose, y towards the left ear, z up, origin
between the ear canals (HUTUBS meshes are). Units: the estimator works in mm; with --units auto a mesh whose
largest extent is below 10 is taken to be in metres. Writes <out>/<name>_left.csv and <name>_right.csv
(index, x_mm, y_mm, z_mm) in the frame of the head, in mm. With --labels-dir, labels named the same way are
read and the mean distance per ear is printed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

from pinna205 import landmarks
from pinna205.config import MODEL_DIR
from pinna205.system import LandmarkExtractor


def load_mesh_mm(path, units: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, process=False, force="mesh")
    V = np.asarray(mesh.vertices, float)
    metres = units == "m" or (units == "auto" and np.ptp(V, axis=0).max() < 10.0)
    return trimesh.Trimesh(vertices=V * (1000.0 if metres else 1.0), faces=np.asarray(mesh.faces), process=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("meshes", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("predictions"))
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--units", choices=["auto", "m", "mm"], default="auto")
    ap.add_argument("--labels-dir", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    x = LandmarkExtractor(a.model_dir, device=a.device)
    errors = []
    for path in a.meshes:
        t0 = time.time()
        left, right = x.extract(load_mesh_mm(path, a.units))
        line = f"{path.stem}: {time.time() - t0:.1f} s"
        for side, X in (("left", left), ("right", right)):
            landmarks.write_csv(a.out / f"{path.stem}_{side}.csv", X)
            truth = a.labels_dir / f"{path.stem}_{side}.csv" if a.labels_dir else None
            if truth is not None and truth.exists():
                e = float(np.linalg.norm(X - landmarks.read_csv(truth), axis=1).mean())
                errors.append(e)
                line += f", {side} {e:.3f} mm"
        print(line, flush=True)
    if errors:
        print(f"mean over {len(errors)} ears: {np.mean(errors):.3f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
