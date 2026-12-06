"""Displacement of the pinna of a mesh by a smooth field built from landmark displacements.

The field at a point is the average of the landmark displacements weighted by a Gaussian of the distance to
each landmark (sigma 2.5 mm), times a fade that is 1 within 4 mm of the nearest landmark and falls to 0 at
12 mm as a squared sine. A weighted average is a convex combination of the displacements, so the field cannot
overshoot between closely spaced landmarks as an interpolating spline does; at a landmark it equals that
landmark's displacement where the displacements of its neighbours within a few sigma agree, and a local
average where they do not (`fidelity` reports how much of the landmark displacement the surface receives).
The field is linear in the displacements: the fields of the components along and across the contours
(`split`, tangents of the true contours from the schema) add up to the field of the full displacement.
`smooth_random` draws the displacements of the controlled perturbation experiment.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..schema import SCHEMA

SIGMA = 2.5             # mm
FADE = (4.0, 12.0)      # mm from the nearest landmark: full field inside, none beyond
CORRELATION = 5.0       # mm, length of the random fields of the perturbation experiment
KINDS = ("along", "across")


def split(gt, pred, schema=SCHEMA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(full, across, along) displacements of the landmarks, split with the tangents of the true contours."""
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    d = pred - gt
    T = schema.tangents(gt)
    along = np.sum(d * T, axis=-1, keepdims=True) * T
    return d, d - along, along


def fade(distance, inner: float = FADE[0], outer: float = FADE[1]) -> np.ndarray:
    t = np.clip((outer - np.asarray(distance, float)) / (outer - inner), 0.0, 1.0)
    return np.sin(0.5 * np.pi * t) ** 2


def field(points, landmarks, disp, sigma: float = SIGMA, fade_mm=FADE, chunk: int = 4096) -> np.ndarray:
    """Displacement (n, 3) of `points` (n, 3) for landmarks (k, 3) displaced by `disp` (k, 3), all in mm."""
    P = np.asarray(points, float)
    L, D = np.asarray(landmarks, float), np.asarray(disp, float)
    out = np.zeros_like(P)
    dmin, _ = cKDTree(L).query(P)
    near = np.flatnonzero(dmin < fade_mm[1])
    for s in range(0, len(near), chunk):
        idx = near[s:s + chunk]
        d2 = ((P[idx, None, :] - L[None]) ** 2).sum(-1)
        w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2.0 * sigma ** 2))
        out[idx] = fade(dmin[idx], *fade_mm)[:, None] * (w @ D) / w.sum(axis=1, keepdims=True)
    return out


def warp(vertices, landmarks, disp, **kw) -> np.ndarray:
    """Vertices moved by the field."""
    V = np.asarray(vertices, float)
    return V + field(V, landmarks, disp, **kw)


def fidelity(landmarks, disp, **kw) -> float:
    """Median over the landmarks of the share of the landmark displacement that the field reproduces there
    (projection of the field on the displacement, divided by its squared length)."""
    D = np.asarray(disp, float)
    F = field(landmarks, landmarks, D, **kw)
    n2 = (D * D).sum(-1)
    ok = n2 > 1e-12
    return float(np.median((F * D).sum(-1)[ok] / n2[ok])) if ok.any() else float("nan")


def quality(V0, V1, faces) -> dict:
    """Faces whose normal turned by more than 90 degrees, range of the area ratio, largest vertex shift (mm)."""
    F = np.asarray(faces)
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
    ratio = np.linalg.norm(n1, axis=1) / np.maximum(np.linalg.norm(n0, axis=1), 1e-300)
    return {"flipped_faces": int(((n0 * n1).sum(1) <= 0).sum()), "area_ratio_min": float(ratio.min()),
            "area_ratio_max": float(ratio.max()),
            "max_shift_mm": float(np.linalg.norm(np.asarray(V1) - np.asarray(V0), axis=1).max())}


def smooth_random(landmarks, rms: float, kind: str, seed: int, length: float = CORRELATION,
                  schema=SCHEMA) -> np.ndarray:
    """Random displacement of the landmarks for the perturbation experiment.

    A Gaussian random vector field over the landmark positions, with squared-exponential covariance of length
    `length` (mm), is reduced to its component along the contour tangent (kind "along") or to the remainder
    (kind "across") and scaled to the root-mean-square `rms` (mm) over the landmarks. For a given seed the two
    kinds come from the same field.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    X = np.asarray(landmarks, float)
    K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / (2.0 * length ** 2))
    jitter = 1e-6
    while True:     # Cholesky rather than an eigenbasis, whose signs may differ between machines
        try:
            root = np.linalg.cholesky(K + jitter * np.eye(len(X)))
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
    G = root @ np.random.default_rng(seed).standard_normal((len(X), 3))
    _, across, along = split(X, X + G, schema)
    v = along if kind == "along" else across
    return v * (rms / np.sqrt(np.mean((v * v).sum(-1))))
