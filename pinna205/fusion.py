"""Fusion of the surface line and the image line with separate weights along the contour and across it.

The two lines err differently: the image line localises on rendered views, the surface line on the mesh, and
the error of both is anisotropic, larger along the contour than across it. A single weight per landmark would
assume that the relative reliability of the lines is the same in both directions. Here the difference
image - surface is split into its component along the tangent of the mean of the two predictions and the
remainder, and every landmark has one weight for each, (w_t, w_b) on a grid in [0, 1]. A landmark's pair
minimises the mean error over the ears it is fitted on, with the error shrunk towards that of the best pair
over all landmarks, which keeps landmarks with noisy errors close to the global choice. The scalar control
restricts the grid to w_t = w_b.

All points are in the canonical frame. Weights are fitted on out-of-fold predictions of the training folds and
applied to the held-out fold; the delivered table is fitted on all folds. Like every system of the benchmark,
the fused points end with resampling by a policy chosen on the training folds and a projection onto the
surface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import contours, folds
from .schema import SCHEMA

STEP = 0.1
SHRINK = 0.25


def components(surface, image) -> tuple[np.ndarray, np.ndarray]:
    """(along, across) parts of image - surface, each (..., n_landmarks, 3), with the tangents of the mean of the
    two predictions."""
    surface, image = np.asarray(surface, float), np.asarray(image, float)
    T = SCHEMA.tangents(0.5 * (surface + image))
    d = image - surface
    along = np.sum(d * T, axis=-1, keepdims=True) * T
    return along, d - along


def grid(scalar: bool = False, step: float = STEP) -> np.ndarray:
    """Candidate (w_t, w_b) pairs, (K, 2)."""
    w = np.round(np.arange(0.0, 1.0 + step / 2, step), 10)
    return np.array([(a, a) for a in w]) if scalar else np.array([(a, b) for a in w for b in w])


@dataclass(frozen=True)
class FusionTable:
    """Per-landmark weights along (wt) and across (wb) the contour."""
    wt: np.ndarray
    wb: np.ndarray
    scalar: bool = False
    shrink: float = SHRINK

    def apply(self, surface, image) -> np.ndarray:
        along, across = components(surface, image)
        return np.asarray(surface, float) + self.wt[:, None] * along + self.wb[:, None] * across

    def to_arrays(self) -> dict:
        return {"wt": self.wt, "wb": self.wb, "scalar": self.scalar, "shrink": self.shrink, "schema": SCHEMA.name}

    @classmethod
    def from_arrays(cls, d) -> "FusionTable":
        if str(d["schema"]) != SCHEMA.name:
            raise ValueError(f"fusion table of schema {d['schema']}, expected {SCHEMA.name}")
        return cls(np.asarray(d["wt"], float), np.asarray(d["wb"], float), bool(d["scalar"]), float(d["shrink"]))


def fit(surface, image, labels, scalar: bool = False, shrink: float = SHRINK, step: float = STEP) -> FusionTable:
    """Weights from predictions and labels of the same ears, each (n, n_landmarks, 3)."""
    along, across = components(surface, image)
    e0 = np.asarray(surface, float) - np.asarray(labels, float)
    G = grid(scalar, step)
    err = np.stack([np.linalg.norm(e0 + wt * along + wb * across, axis=-1).mean(axis=0) for wt, wb in G])
    k = ((1 - shrink) * err + shrink * err.mean(axis=1, keepdims=True)).argmin(axis=0)       # (n_landmarks,)
    return FusionTable(G[k, 0], G[k, 1], scalar, shrink)


def choose_policy(surface, image, names, label_fn, mesh_fn, among, scalar: bool = False,
                  shrink: float = SHRINK, policies=contours.POLICIES) -> tuple[str, dict[str, float]]:
    """The resampling policy with the lowest mean error when every fold j of `among` is fused with a table
    fitted on the other folds of `among`, resampled (learned positions from the same folds) and snapped onto
    its surface. Reads labels of the folds in `among` only; returns the policy and the mean error of each."""
    S, I, names = np.asarray(surface, float), np.asarray(image, float), np.asarray(names)
    fold = np.array([folds.fold_of_ear(str(e)) for e in names])
    scores = {p: [] for p in policies}
    for j in among:
        fit_on = np.isin(fold, list(among)) & (fold != j)
        G = np.stack([label_fn(str(e)) for e in names[fit_on]])
        X = fit(S[fit_on], I[fit_on], G, scalar, shrink).apply(S[fold == j], I[fold == j])
        resamplers = {p: contours.Resampler.fit(p, G) for p in policies}
        for e, x in zip(names[fold == j], X):
            truth, mesh = label_fn(str(e)), mesh_fn(str(e))
            for p, r in resamplers.items():
                scores[p].append(float(np.linalg.norm(contours.refine(x, mesh, r) - truth, axis=-1).mean()))
    means = {p: float(np.mean(v)) for p, v in scores.items()}
    return min(means, key=means.get), means


def out_of_fold(surface, image, names, label_fn, mesh_fn=None, scalar: bool = False, shrink: float = SHRINK,
                policies=contours.POLICIES) -> tuple[np.ndarray, dict[int, dict]]:
    """Out-of-fold fusion of two sets of out-of-fold predictions (n, n_landmarks, 3), canonical frame.

    For fold k, inside folds.guard(k): the table is fitted on the ears of the other folds; with `mesh_fn`, the
    resampling policy is chosen among `policies` by `choose_policy` over the other folds, and the fused points of
    fold k are resampled (learned positions from the training labels) and snapped onto their surface. Without
    `mesh_fn` the raw fused points are returned. `label_fn(ear)` gives the canonical-frame label and is only
    called for ears of training folds. Returns the points and, per fold, the table, policy and policy scores.
    """
    S, I = np.asarray(surface, float), np.asarray(image, float)
    names = list(names)
    fold = np.array([folds.fold_of_ear(e) for e in names])
    out = np.full(S.shape, np.nan)
    report = {}
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        others = sorted(set(fold[tr].tolist()))
        with folds.guard(k):
            G = np.stack([label_fn(e) for e, t in zip(names, tr) if t])
            table = fit(S[tr], I[tr], G, scalar, shrink)
            policy, scores, resampler = None, {}, None
            if mesh_fn is not None:
                policy, scores = choose_policy(S, I, names, label_fn, mesh_fn, others, scalar, shrink, policies)
                resampler = contours.Resampler.fit(policy, G)
        X = table.apply(S[te], I[te])
        if resampler is not None:
            X = np.stack([contours.refine(x, mesh_fn(e), resampler) for x, e in zip(X, np.asarray(names)[te])])
        out[te] = X
        report[k] = {"table": table, "policy": policy, "policy_scores": scores}
    return out, report
