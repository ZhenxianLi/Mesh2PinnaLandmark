"""Learned correction of the bias of surface fitting.

Surface fitting is biased: many shapes explain one surface, and the fit settles on whichever the optimiser
reaches, not on the anatomically right one, so a fit can match the surface closely while its landmarks are
off. The bias can be learned, because on a training ear both sides are known: the coefficients that surface
fitting produces without labels, and the right answer (the labels, or the coefficients of the
landmark-constrained registration). A regression from one to the other transfers to unlabelled ears.

The corrections are linear and ridge-regularised: with a few tens of training ears per fold and tens of
coefficients, anything heavier would fit the noise of the training fold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import SCHEMA


def _ridge(X, Y, alpha: float) -> np.ndarray:
    """Slope and intercept (n_features + 1, n_targets) of a ridge regression with an unpenalised intercept.

    Both sides are centred, so the intercept drops out of the penalised system and is recovered afterwards.
    """
    x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
    Xc = X - x_mean
    slope = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (Y - y_mean))
    return np.vstack([slope, y_mean - x_mean @ slope])


def _as_batch(coeffs, n_features: int) -> tuple[np.ndarray, bool]:
    single = np.asarray(coeffs).ndim == 1
    batch = np.atleast_2d(np.asarray(coeffs, float))
    if batch.shape[1] != n_features:
        raise ValueError(f"expected {n_features} coefficients, got {batch.shape[1]}")
    return batch, single


@dataclass
class CoefficientCorrector:
    """Ridge map from surface-fitted coefficients to those of the landmark-constrained registration."""
    weights: np.ndarray      # (n_features + 1, n_features)
    n_features: int
    alpha: float

    @classmethod
    def fit(cls, fitted, true, alpha: float = 10.0) -> "CoefficientCorrector":
        """`fitted` and `true` are (n_ears, n_coeffs)."""
        fitted, true = np.asarray(fitted, float), np.asarray(true, float)
        if fitted.shape != true.shape:
            raise ValueError(f"fitted {fitted.shape} and true {true.shape} differ")
        return cls(weights=_ridge(fitted, true, alpha), n_features=fitted.shape[1], alpha=alpha)

    def apply(self, coeffs) -> np.ndarray:
        batch, single = _as_batch(coeffs, self.n_features)
        out = np.c_[batch, np.ones(len(batch))] @ self.weights
        return out[0] if single else out

    def to_arrays(self) -> dict:
        return {"weights": self.weights, "n_features": self.n_features, "alpha": self.alpha}

    @classmethod
    def from_arrays(cls, d) -> "CoefficientCorrector":
        return cls(weights=np.asarray(d["weights"], float), n_features=int(d["n_features"]),
                   alpha=float(d["alpha"]))


@dataclass
class LandmarkCorrector:
    """Ridge map from surface-fitted coefficients straight to the landmarks, in the model frame.

    Predicting the landmarks rather than coefficients optimises the quantity that is scored. Every landmark
    coordinate gets the same weight.

    Two optional features, off by default, give the map a size-dependent gain: surface fitting tends to recover
    a smaller share of the shape amplitude on large ears than on typical ones, and one linear slope must
    compromise between the two.
      size_interaction  the leading coefficients times a size score; the score is a linear function of the
                        coefficients fitted to the spread of the training labels (the leading mode is not size)
      nonlinear_modes   c |c| of the leading coefficients: odd, and pulling only on extreme coefficients
    """
    weights: np.ndarray                    # (n_features + 1, 3 n_landmarks), n_features after expansion
    n_features: int                        # number of fitted coefficients
    alpha: float
    nonlinear_modes: int = 0
    nonlinear_scale: np.ndarray | None = None
    size_interaction: int = 0
    size_direction: np.ndarray | None = None
    size_offset: float = 0.0
    size_scale: float = 1.0

    def _features(self, coeffs: np.ndarray) -> np.ndarray:
        out = coeffs
        if self.size_interaction > 0 and self.size_direction is not None:
            k = min(self.size_interaction, coeffs.shape[1])
            s = (coeffs @ self.size_direction - self.size_offset) / max(self.size_scale, 1e-9)
            out = np.hstack([out, coeffs[:, :k] * s[:, None]])
        if self.nonlinear_modes > 0 and self.nonlinear_scale is not None:
            head = coeffs[:, :len(self.nonlinear_scale)]
            out = np.hstack([out, head * np.abs(head) / self.nonlinear_scale])
        return out

    @classmethod
    def fit(cls, fitted, true_landmarks, alpha: float = 3000.0, nonlinear_modes: int = 0,
            size_interaction: int = 0) -> "LandmarkCorrector":
        """`fitted` (n, K) surface-fit coefficients; `true_landmarks` (n, n_landmarks, 3) in the model frame."""
        fitted = np.asarray(fitted, float)
        targets = np.asarray(true_landmarks, float)
        if targets.shape[1:] != (SCHEMA.n_landmarks, 3) or len(targets) != len(fitted):
            raise ValueError(f"fitted {fitted.shape} and landmarks {targets.shape} do not match")
        out = cls(weights=np.zeros(0), n_features=fitted.shape[1], alpha=alpha, nonlinear_modes=nonlinear_modes,
                  size_interaction=size_interaction)
        if size_interaction > 0:
            spread = np.linalg.norm(targets - targets.mean(axis=1, keepdims=True), axis=2).mean(axis=1)
            sol, *_ = np.linalg.lstsq(np.c_[fitted, np.ones(len(fitted))], spread, rcond=None)
            proj = fitted @ sol[:-1]
            out.size_direction, out.size_offset = sol[:-1], float(proj.mean())
            out.size_scale = float(max(proj.std(), 1e-9))
        if nonlinear_modes > 0:
            head = fitted[:, :min(nonlinear_modes, fitted.shape[1])]
            out.nonlinear_scale = np.maximum(np.abs(head).std(axis=0), 1e-9)   # same scale as the linear terms
        out.weights = _ridge(out._features(fitted), targets.reshape(len(targets), -1), alpha)
        return out

    def apply(self, coeffs) -> np.ndarray:
        """Landmarks (n_landmarks, 3), or a batch of them, in the model frame."""
        batch, single = _as_batch(coeffs, self.n_features)
        X = self._features(batch)
        out = (np.c_[X, np.ones(len(X))] @ self.weights).reshape(len(X), -1, 3)
        return out[0] if single else out

    def to_arrays(self) -> dict:
        empty = np.zeros(0)
        return {"weights": self.weights, "n_features": self.n_features, "alpha": self.alpha,
                "nonlinear_modes": self.nonlinear_modes,
                "nonlinear_scale": empty if self.nonlinear_scale is None else self.nonlinear_scale,
                "size_interaction": self.size_interaction,
                "size_direction": empty if self.size_direction is None else self.size_direction,
                "size_offset": self.size_offset, "size_scale": self.size_scale}

    @classmethod
    def from_arrays(cls, d) -> "LandmarkCorrector":
        nl, sd = np.asarray(d["nonlinear_scale"], float), np.asarray(d["size_direction"], float)
        return cls(weights=np.asarray(d["weights"], float), n_features=int(d["n_features"]),
                   alpha=float(d["alpha"]), nonlinear_modes=int(d["nonlinear_modes"]),
                   nonlinear_scale=nl if nl.size else None, size_interaction=int(d["size_interaction"]),
                   size_direction=sd if sd.size else None, size_offset=float(d["size_offset"]),
                   size_scale=float(d["size_scale"]))


def true_coefficients(model, registered_vertices, pose=None) -> np.ndarray:
    """Coefficients of a registered training ear: what the surface fit should have found.

    The registration used the labels, so it carries the right correspondence; `pose` maps the model frame into
    the frame of the ear (the pose of its surface fit).
    """
    v = np.asarray(registered_vertices, float)
    return model.encode(v if pose is None else pose.inverse().apply(v))
