"""Combination of the view groups of the image line, its post-processing, and the choice of its settings.

Per landmark the groups are merged by a weighted geometric median (Weiszfeld). The weight of a group at a
landmark is its mean error there on training ears raised to the power -wpow: how reliable a view is depends on
the landmark (occlusion, grazing incidence), and the median shrugs off a group that fails on one point. The
merged estimate is snapped onto the surface, regularised by a soft fit of the shape model of the training
labels (ssm2d) whose observation weights follow the expected error of the merge at each landmark, snapped
again, and resampled along the contours by the Resampler passed in (`pinna205.contours.refine`).

K (components of the shape model; 0 skips the shape fit), lam (its penalty) and wpow are chosen by a
cross-validation nested inside the training folds: for a held-out fold k the training ears are split by their
own folds, every candidate is fitted on all but one of these and scored on the remaining one, and the best
candidate is fitted on all training ears and applied to fold k. `cross_validate` builds every fold under
`folds.guard(k)`, so a label of fold k cannot be read before fold k has been predicted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .. import folds
from ..contours import Resampler, refine, snap_to_surface
from ..schema import SCHEMA
from ..shape import ShapeModel
from .ssm2d import build_ssm, fit_ssm

GRID = {"K": (0, 20, 40, 60), "lam": (0.1, 0.3, 1.0, 3.0), "wpow": (4.0, 8.0)}   # the registered grid
SSM_WEIGHT = 2.0       # power of the expected error in the observation weights of the shape fit
POOLS = ("point", "block")       # distances of the median per landmark, or pooled over SCHEMA.blocks


def weighted_geometric_median(points, weights, blocks=None, iters: int = 64, tol: float = 1e-7) -> np.ndarray:
    """Per-landmark weighted geometric median of group estimates (G, n, 3) with weights (G, n).

    With `blocks` (half-open landmark ranges) the distance of a group to the current estimate is pooled (RMS)
    over each block, so a group is down-weighted along a whole block (by default a contour) at once.
    """
    P, w = np.asarray(points, float), np.asarray(weights, float)
    x = (w[..., None] * P).sum(0) / w.sum(0)[:, None]
    for _ in range(iters):
        d = np.linalg.norm(P - x[None], axis=2)
        for a, b in blocks or ():
            d[:, a:b] = np.sqrt((d[:, a:b] ** 2).mean(1, keepdims=True))
        v = w / np.maximum(d, 1e-9)
        nx = (v[..., None] * P).sum(0) / v.sum(0)[:, None]
        if np.max(np.abs(nx - x)) < tol:
            return nx
        x = nx
    return x


def group_errors(preds, labels) -> np.ndarray:
    """Mean distance (G, n) of every group at every landmark over the ears: preds (G, N, n, 3), labels
    (N, n, 3)."""
    d = np.linalg.norm(np.asarray(preds, float) - np.asarray(labels, float)[None], axis=-1)
    return np.nanmean(np.where(np.isfinite(d), d, np.nan), axis=1)


def _snap(points, mesh):
    return points if mesh is None else snap_to_surface(points, mesh)


def _merge(points, weights, pool: str) -> np.ndarray:
    P = np.asarray(points, float)
    if len(P) == 1:
        return P[0].copy()
    return weighted_geometric_median(P, weights, SCHEMA.blocks if pool == "block" else None)


@dataclass
class Combiner:
    """Merge of named groups plus the post-processing, with every table estimated from training ears."""
    groups: tuple[str, ...]
    weights: np.ndarray            # (G, n) group weights per landmark
    point_weights: np.ndarray      # (n,) observation weights of the shape fit, mean 1
    model: ShapeModel
    K: int
    lam: float
    wpow: float
    resampler: Resampler
    pool: str = "point"

    @staticmethod
    def tables(merr, wpow: float, ssm_weight: float = SSM_WEIGHT) -> tuple[np.ndarray, np.ndarray]:
        """(group weights, observation weights) from the training errors (G, n) of the groups."""
        merr = np.maximum(np.asarray(merr, float), 1e-6)
        wg = merr ** (-wpow)
        expected = (wg * merr).sum(0) / wg.sum(0)
        sw = expected ** (-ssm_weight) if ssm_weight > 0 else np.ones(merr.shape[1])
        return wg, sw / sw.mean()

    @classmethod
    def fit(cls, groups, preds, labels, K: int, lam: float, wpow: float, resampler: Resampler,
            ssm_weight: float = SSM_WEIGHT, pool: str = "point") -> "Combiner":
        """Tables from the out-of-fold predictions (G, N, n, 3) of the groups on training ears and their
        labels."""
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        wg, sw = cls.tables(group_errors(preds, labels), wpow, ssm_weight)
        model = build_ssm(labels, K)
        return cls(tuple(groups), wg, sw, model, min(int(K), model.n_components), float(lam), float(wpow),
                   resampler, pool)

    def merge(self, points) -> np.ndarray:
        """Geometric median of the group estimates: an array (G, n, 3) in the order of `groups`, or a dict of
        the groups at hand (a missing group drops out of the vote)."""
        if not isinstance(points, dict):
            return _merge(points, self.weights, self.pool)
        idx = [i for i, g in enumerate(self.groups) if g in points]
        if not idx:
            raise ValueError("none of the groups of the combiner is present")
        return _merge(np.stack([points[self.groups[i]] for i in idx]), self.weights[idx], self.pool)

    def finish(self, x, mesh=None) -> np.ndarray:
        """Snap, shape fit, snap, resampling (with snapping) of a merged estimate."""
        p = _snap(x, mesh)
        q = _snap(fit_ssm(p, self.model, self.K, self.lam, self.point_weights), mesh)
        return refine(q, mesh, self.resampler, snap=mesh is not None)

    def __call__(self, points, mesh=None) -> np.ndarray:
        return self.finish(self.merge(points), mesh)

    def to_arrays(self, prefix: str = "") -> dict:
        d = {"groups": np.asarray(self.groups), "weights": self.weights, "point_weights": self.point_weights,
             "ssm_mean": self.model.mean, "ssm_centre": self.model.centre,
             "ssm_components": self.model.components, "ssm_variance": self.model.variance,
             "K": self.K, "lam": self.lam, "wpow": self.wpow, "pool": self.pool, **self.resampler.to_arrays()}
        return {prefix + k: v for k, v in d.items()}

    @classmethod
    def from_arrays(cls, d, prefix: str = "") -> "Combiner":
        a = {k[len(prefix):]: d[k] for k in d.keys() if k.startswith(prefix)}
        model = ShapeModel(mean=np.asarray(a["ssm_mean"], float),
                           components=np.asarray(a["ssm_components"], float),
                           variance=np.asarray(a["ssm_variance"], float), allow_scale=True,
                           centre=np.asarray(a["ssm_centre"], float))
        return cls(tuple(str(x) for x in a["groups"]), np.asarray(a["weights"], float),
                   np.asarray(a["point_weights"], float), model, int(a["K"]), float(a["lam"]), float(a["wpow"]),
                   Resampler.from_arrays(a), str(a["pool"]))


def candidates(grid: dict, n_train: int) -> list[tuple[int, float, float]]:
    """(K, lam, wpow) of the grid; K is kept below the number of training ears, which bounds the components."""
    out = []
    for K in grid["K"]:
        for lam in grid["lam"]:
            for wpow in grid["wpow"]:
                c = (min(int(K), n_train - 1), float(lam), float(wpow))
                if c not in out:
                    out.append(c)
    return out


def inner_scores(groups, preds, labels, inner_fold, meshes, policy: str, grid: dict = GRID,
                 ssm_weight: float = SSM_WEIGHT, pool: str = "point") -> dict:
    """Mean error of every candidate, each inner fold predicted by tables fitted on the other inner folds.

    preds (G, N, n, 3) and labels (N, n, 3) are those of training ears only; `inner_fold` gives their folds.
    """
    inner_fold = np.asarray(inner_fold)
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    if len(set(inner_fold.tolist())) < 2:
        raise ValueError("the nested selection needs training ears from at least two folds")
    errs: dict[tuple, list] = {}
    for j in sorted(set(inner_fold.tolist())):
        tr = inner_fold != j
        merr = group_errors(preds[:, tr], labels[tr])
        cands = candidates(grid, int(tr.sum()))
        model = build_ssm(labels[tr], max(c[0] for c in cands))
        res = Resampler.fit(policy, labels[tr])
        for wpow in sorted({c[2] for c in cands}):
            wg, sw = Combiner.tables(merr, wpow, ssm_weight)
            for i in np.flatnonzero(~tr):
                p = _snap(_merge(preds[:, i], wg, pool), meshes[i])
                for c in (c for c in cands if c[2] == wpow):
                    q = _snap(fit_ssm(p, model, c[0], c[1], sw), meshes[i])
                    f = refine(q, meshes[i], res, snap=meshes[i] is not None)
                    errs.setdefault(c, []).append(float(np.linalg.norm(f - labels[i], axis=1).mean()))
    return {c: float(np.mean(v)) for c, v in errs.items()}


def select(groups, preds, labels, inner_fold, meshes, policy: str, grid: dict = GRID,
           ssm_weight: float = SSM_WEIGHT, pool: str = "point") -> tuple[dict, dict]:
    """(best settings, scores of all candidates); ties go to the first candidate in the order of the grid."""
    scores = inner_scores(groups, preds, labels, inner_fold, meshes, policy, grid, ssm_weight, pool)
    K, lam, wpow = min(scores, key=scores.get)
    return {"K": K, "lam": lam, "wpow": wpow}, scores


def _named(scores: dict) -> dict:
    return {f"K{c[0]}_lam{c[1]:g}_wpow{c[2]:g}": s for c, s in scores.items()}


def cross_validate(groups, preds, ears, label_of: Callable[[str], np.ndarray], mesh_of: Callable, policy: str,
                   grid: dict = GRID, ssm_weight: float = SSM_WEIGHT, pool: str = "point",
                   log=print) -> tuple[np.ndarray, dict]:
    """Out-of-fold combined predictions (N, n, 3) and, per fold, the chosen settings and their scores.

    preds (G, N, n, 3) are the out-of-fold predictions of the groups on `ears`; `label_of(ear)` reads a label
    (and must report it to the fold guard, as the readers of pinna205 do); `mesh_of(ear)` gives the surface to
    snap onto, or None. Everything used for fold k is estimated under folds.guard(k).
    """
    ears = list(ears)
    fold = np.array([folds.fold_of_ear(e) for e in ears])
    out = np.full((len(ears),) + np.shape(preds)[2:], np.nan)
    report = {}
    for k in sorted(set(fold.tolist())):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        with folds.guard(k) as g:
            labels = np.stack([label_of(ears[i]) for i in tr])
            meshes = [mesh_of(ears[i]) for i in tr]
            params, scores = select(groups, preds[:, tr], labels, fold[tr], meshes, policy, grid, ssm_weight,
                                    pool)
            comb = Combiner.fit(groups, preds[:, tr], labels, resampler=Resampler.fit(policy, labels),
                                ssm_weight=ssm_weight, pool=pool, **params)
            for i in te:
                out[i] = comb(preds[:, i], mesh_of(ears[i]))
            touched = sorted(g.touched)
        report[k] = {"chosen": params, "scores": _named(scores), "train_ears": len(tr), "test_ears": len(te),
                     "labels_read": len(touched)}
        log(f"fold {k}: K {params['K']} lam {params['lam']:g} wpow {params['wpow']:g} "
            f"(inner error {min(scores.values()):.4f} mm on {len(tr)} training ears)")
    return out, report


def fit_final(groups, preds, ears, label_of: Callable[[str], np.ndarray], mesh_of: Callable, policy: str,
              grid: dict = GRID, ssm_weight: float = SSM_WEIGHT, pool: str = "point") -> tuple[Combiner, dict]:
    """The combiner of the delivered model: settings chosen by cross-validation over all folds, tables fitted on
    all ears. It has no held-out fold, so it may read every label."""
    ears = list(ears)
    labels = np.stack([label_of(e) for e in ears])
    fold = np.array([folds.fold_of_ear(e) for e in ears])
    meshes = [mesh_of(e) for e in ears]
    params, scores = select(groups, preds, labels, fold, meshes, policy, grid, ssm_weight, pool)
    comb = Combiner.fit(groups, preds, labels, resampler=Resampler.fit(policy, labels), ssm_weight=ssm_weight,
                        pool=pool, **params)
    return comb, {"chosen": params, "scores": _named(scores)}
