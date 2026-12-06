"""Similarity alignment and the linear shape model over landmark configurations.

The landmarks of an ear are strongly correlated, so a PCA basis built from the training ears reconstructs an
unseen ear with a few tens of components. Predictions are therefore parameterised as shape coefficients plus a
pose rather than as free coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rigid:
    """A similarity transform x -> scale * x @ R.T + t."""
    rotation: np.ndarray
    translation: np.ndarray
    scale: float = 1.0

    def apply(self, points) -> np.ndarray:
        return self.scale * np.asarray(points, float) @ self.rotation.T + self.translation

    def inverse(self) -> "Rigid":
        r = self.rotation.T
        s = 1.0 / self.scale
        return Rigid(rotation=r, translation=-s * self.translation @ r.T, scale=s)

    def compose(self, first: "Rigid") -> "Rigid":
        """The transform that applies `first`, then this one."""
        return Rigid(rotation=self.rotation @ first.rotation,
                     translation=self.scale * first.translation @ self.rotation.T + self.translation,
                     scale=self.scale * first.scale)


IDENTITY = Rigid(np.eye(3), np.zeros(3))


def procrustes(source, target, allow_scale: bool = False, weights=None) -> Rigid:
    """Optimal transform taking `source` onto `target` (Kabsch, Umeyama with scale), optionally weighted."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    w = np.ones(len(source)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mu_s, mu_t = w @ source, w @ target
    s_c, t_c = source - mu_s, target - mu_t
    u, sigma, vt = np.linalg.svd((w[:, None] * s_c).T @ t_c)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    scale = 1.0
    if allow_scale:
        scale = float((sigma * np.array([1.0, 1.0, d])).sum() / max((w[:, None] * s_c ** 2).sum(), 1e-12))
    return Rigid(rotation=rotation, translation=mu_t - scale * mu_s @ rotation.T, scale=scale)


def align(source, target, allow_scale: bool = False) -> np.ndarray:
    """`source` moved by its optimal transform onto `target`."""
    return procrustes(source, target, allow_scale=allow_scale).apply(source)


def centroid_size(shape) -> float:
    s = np.asarray(shape, float)
    return float(np.linalg.norm(s - s.mean(axis=0)))


def generalized_procrustes(shapes, allow_scale: bool = False, iterations: int = 5,
                           tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Align a stack of shapes (n, m, 3) to their common mean; returns (aligned, mean).

    With scaling the mean is held at the size of the first shape: otherwise every round shrinks it a little
    (each shape is scaled towards a mean that is smaller than the shapes), and the alignment never converges.
    """
    aligned = np.asarray(shapes, float).copy()
    mean = aligned[0]
    size = centroid_size(mean)
    for _ in range(iterations):
        for i, shape in enumerate(aligned):
            aligned[i] = align(shape, mean, allow_scale=allow_scale)
        new_mean = aligned.mean(axis=0)
        if allow_scale:
            c = new_mean.mean(axis=0)
            new_mean = c + (new_mean - c) * size / max(centroid_size(new_mean), 1e-12)
        shift = float(np.linalg.norm(new_mean - mean))
        mean = new_mean
        if shift < tol:
            break
    return aligned, mean


@dataclass
class ShapeModel:
    """PCA over Procrustes-aligned landmark configurations.

    `mean` is the reference a shape is aligned to and `centre` the mean of the aligned training shapes, around
    which the components are taken. Without scaling the two coincide; with scaling the reference is held at a
    fixed size and the aligned shapes average to a slightly smaller shape, so both are kept.
    """
    mean: np.ndarray           # (m, 3)
    components: np.ndarray     # (K, 3 m)
    variance: np.ndarray       # (K,)
    allow_scale: bool = False
    centre: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.centre is None:
            self.centre = np.asarray(self.mean, float).copy()

    @property
    def n_components(self) -> int:
        return len(self.components)

    @classmethod
    def fit(cls, shapes, n_components: int, allow_scale: bool = False) -> "ShapeModel":
        aligned, mean = generalized_procrustes(shapes, allow_scale=allow_scale)
        centre = aligned.mean(axis=0)
        flat = aligned.reshape(len(aligned), -1) - centre.reshape(-1)
        _, singular, vt = np.linalg.svd(flat, full_matrices=False)     # far fewer samples than dimensions
        k = min(n_components, len(singular))
        return cls(mean=mean, components=vt[:k], variance=singular[:k] ** 2 / max(len(flat) - 1, 1),
                   allow_scale=allow_scale, centre=centre)

    def encode(self, shape) -> np.ndarray:
        """Coefficients of a shape already aligned to the mean."""
        return self.components @ (np.asarray(shape, float).reshape(-1) - self.centre.reshape(-1))

    def decode(self, coeffs) -> np.ndarray:
        """Shape of the given leading coefficients, in the frame of the mean."""
        c = np.asarray(coeffs, float)
        return (self.centre.reshape(-1) + c @ self.components[:len(c)]).reshape(self.mean.shape)

    def reconstruct(self, shape, n_components: int | None = None) -> np.ndarray:
        """Align to the mean, project on the leading components, map back to the frame of the input."""
        t = procrustes(shape, self.mean, allow_scale=self.allow_scale)
        c = self.encode(t.apply(shape))
        return t.inverse().apply(self.decode(c if n_components is None else c[:n_components]))

    def clamp(self, coeffs, n_sigma: float = 3.0) -> np.ndarray:
        """Coefficients restricted to n_sigma standard deviations of their component."""
        c = np.asarray(coeffs, float)
        limit = n_sigma * np.sqrt(np.maximum(self.variance[:len(c)], 1e-12))
        return np.clip(c, -limit, limit)
