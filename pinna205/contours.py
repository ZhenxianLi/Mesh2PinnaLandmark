"""Post-processing of predicted contours: resampling along each contour and snapping onto the surface.

This is the one resampler of the package; stage A, both lines and the fusion use it. Three policies, chosen on
the training folds (experiments/REGISTRY.md):
  none     the predicted points stay where they are
  uniform  the points of every anchor-to-anchor segment are spread evenly in arc length between its ends
  learned  they are placed at the mean relative arc-length positions of the training labels
Under all three the anchors (here the two ends of every contour) keep their predicted positions. A relative
position is the chord length from the first point of the segment over the length of the segment, measured on
the 3D polyline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline

from .schema import SCHEMA

POLICIES = ("none", "uniform", "learned")


def segments(schema=SCHEMA) -> list[np.ndarray]:
    """Landmark indices of every anchor-to-anchor segment, contour by contour, both anchors included; the last
    segment of a closed contour wraps around."""
    out = []
    for c in schema.contours:
        for a, b in c.segments():
            out.append(np.arange(a, b + 1) if a < b else np.r_[np.arange(a, c.stop), np.arange(c.start, b + 1)])
    return out


def arc_length(points) -> np.ndarray:
    """Cumulative chord length along a polyline, starting at 0."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def relative_positions(points) -> np.ndarray:
    t = arc_length(np.asarray(points, float))
    return t / t[-1] if t[-1] > 0 else np.linspace(0.0, 1.0, len(t))


def uniform_fractions(schema=SCHEMA) -> np.ndarray:
    """Relative positions of evenly spaced points, all segments concatenated."""
    return np.concatenate([np.linspace(0.0, 1.0, len(s)) for s in segments(schema)])


def learn_fractions(labels, schema=SCHEMA) -> np.ndarray:
    """Mean relative positions of the points of a stack of labels (n, n_landmarks, 3), segments concatenated."""
    L = np.asarray(labels, float)
    return np.concatenate([np.mean([relative_positions(x[s]) for x in L], axis=0) for s in segments(schema)])


def _sample(curve: np.ndarray, targets: np.ndarray, smooth: bool) -> np.ndarray:
    """Points of a polyline at the given relative positions; a cubic spline through it when `smooth`."""
    t = arc_length(curve)
    keep = np.concatenate([[True], np.diff(t) > 1e-9])   # points snapped onto one vertex coincide
    curve, t = curve[keep], t[keep]
    if len(curve) < 2 or t[-1] <= 0:
        return np.repeat(curve[:1], len(targets), axis=0)
    t = t / t[-1]
    if smooth and len(curve) >= 4:
        return np.asarray(CubicSpline(t, curve, axis=0, bc_type="natural")(targets))
    return np.stack([np.interp(targets, t, curve[:, k]) for k in range(curve.shape[1])], axis=-1)


def resample(X, fractions, smooth: bool = True, schema=SCHEMA) -> np.ndarray:
    """Move the points of every segment of one ear (n_landmarks, 3) to the given relative positions."""
    X = np.asarray(X, float)
    out = X.copy()
    pos = 0
    for s in segments(schema):
        f = fractions[pos:pos + len(s)]
        pos += len(s)
        if len(s) > 2:
            out[s] = _sample(X[s], f, smooth)
    if pos != len(fractions):
        raise ValueError(f"{len(fractions)} fractions for {pos} segment points")
    return out


@dataclass(frozen=True)
class Resampler:
    """A resampling policy with its relative positions (None for `none`)."""
    policy: str = "none"
    fractions: np.ndarray | None = None

    @classmethod
    def fit(cls, policy: str, labels=None, schema=SCHEMA) -> "Resampler":
        """The policy, with its positions learned from `labels` (the training ears) for `learned`."""
        if policy == "none":
            return cls("none")
        if policy == "uniform":
            return cls("uniform", uniform_fractions(schema))
        if policy == "learned":
            if labels is None:
                raise ValueError("the learned policy needs the labels of the training ears")
            return cls("learned", learn_fractions(labels, schema))
        raise ValueError(f"policy must be one of {POLICIES}, not {policy!r}")

    def __call__(self, X) -> np.ndarray:
        return np.asarray(X, float).copy() if self.policy == "none" else resample(X, self.fractions)

    def to_arrays(self) -> dict:
        return {"resample_policy": self.policy,
                "resample_fractions": np.zeros(0) if self.fractions is None else self.fractions}

    @classmethod
    def from_arrays(cls, d) -> "Resampler":
        policy = str(d["resample_policy"])
        return cls(policy, None if policy == "none" else np.asarray(d["resample_fractions"], float))


def snap_to_surface(points, mesh: trimesh.Trimesh, max_shift: float | None = None) -> np.ndarray:
    """Closest points of the surface; a point farther than `max_shift` (mm) stays where it is."""
    points = np.asarray(points, float)
    closest, distance, _ = mesh.nearest.on_surface(points)
    if max_shift is not None:
        far = np.abs(distance) > max_shift
        closest[far] = points[far]
    return np.asarray(closest)


def refine(X, mesh: trimesh.Trimesh | None = None, resampler: Resampler | None = None, snap: bool = True,
           iterations: int = 2) -> np.ndarray:
    """Alternate resampling and snapping: snapping disturbs the spacing and resampling lifts points off the
    surface, so a couple of rounds settle on points that are both on the surface and placed by the policy."""
    out = np.asarray(X, float)
    resampler = resampler or Resampler()
    for _ in range(max(1, iterations)):
        out = resampler(out)
        if snap and mesh is not None:
            out = snap_to_surface(out, mesh)
    return out
