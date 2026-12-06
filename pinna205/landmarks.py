"""Landmark files of the benchmark: one CSV per ear (index, x, y, z in mm) and one npz with all ears."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import SCHEMA

HEADER = "index,x_mm,y_mm,z_mm"


def ear_name(subject: str, side: str) -> str:
    return f"{subject}_{side}"


def write_csv(path, points) -> None:
    P = np.asarray(points, float)
    if P.shape != (SCHEMA.n_landmarks, 3):
        raise ValueError(f"expected {(SCHEMA.n_landmarks, 3)}, got {P.shape}")
    rows = [HEADER] + [f"{i},{x:.4f},{y:.4f},{z:.4f}" for i, (x, y, z) in enumerate(P)]
    Path(path).write_text("\n".join(rows) + "\n")


def read_csv(path) -> np.ndarray:
    lines = Path(path).read_text().strip().splitlines()
    if lines[0] != HEADER:
        raise ValueError(f"{path}: unexpected header {lines[0]!r}")
    P = np.array([[float(v) for v in line.split(",")[1:]] for line in lines[1:]])
    if P.shape != (SCHEMA.n_landmarks, 3):
        raise ValueError(f"{path}: expected {(SCHEMA.n_landmarks, 3)}, got {P.shape}")
    return P


def save_set(path, names, points, **extra) -> None:
    """All ears in one file: names (n,), points (n, landmarks, 3) in mm, plus any extra arrays."""
    P = np.asarray(points, float)
    if P.ndim != 3 or P.shape[1:] != (SCHEMA.n_landmarks, 3) or len(names) != len(P):
        raise ValueError(f"bad landmark set: {len(names)} names, points {P.shape}")
    np.savez_compressed(path, names=np.asarray(names), points=P, schema=SCHEMA.name, **extra)


def load_set(path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    if str(d.get("schema")) != SCHEMA.name:
        raise ValueError(f"{path}: schema {d.get('schema')} is not {SCHEMA.name}")
    return d
