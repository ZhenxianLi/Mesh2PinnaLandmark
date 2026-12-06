"""Combination of the members of the surface line, and the ensemble that runs a bundle at inference.

A member is one training recipe (registry.py): five fold models and, optionally, a model trained on all ears.
Members differ in what they are given (geometry only, or also the stage-A prior), in the auxiliary loss and in
the frame they work in (the canonical frame of the ear cache, or a canonical pose). They share one set of
surface operators per ear: the Laplacian eigenbasis is intrinsic, so the rotation into a canonical pose changes
only coordinates and normals, and the eigensolve, which dominates the cost, is paid once per ear.

Member predictions are combined per landmark with a weighted geometric median. The weight of member m at
landmark l is its family weight (every family counts equally, whatever its number of seeds) times the inverse
p-th power of its mean out-of-fold error at that landmark. The Weiszfeld distances can be pooled over the
blocks of SCHEMA (by default the contours): a member that slides along a contour is wrong on the whole contour
at once, and is then down-weighted on all of it. The errors, p and the pooling are estimated on training folds
only (`cross_validated_combination`). The stage-A prior can take part as one more source.

Bundle layout (scripts/surface/bundle_surface.py), by default MODEL_DIR/surface:
    config.json        schema, pooling, sources, and per member its recipe and model files with their weights
    tables.npz         combination weights (sources x landmarks) and the out-of-fold errors behind them
    <member>/fold<k>.pt, <member>/final.pt
                       weights in float16, with the canonical reference of the model for the canonical pose
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import trimesh

from .. import contours, folds
from ..config import MODEL_DIR
from ..schema import SCHEMA
from .data import canonical_rotation, input_features, operator_tensors
from .model import LandmarkDiffusionNet, load_checkpoint
from .operators import compute_operators
from .registry import model_config

POOLINGS = ("contour", "landmark")
P_GRID = (0.0, 4.0, 8.0, 12.0, 16.0)
PRIOR_SOURCE = "prior"
BUNDLE_DIR = MODEL_DIR / "surface"


def pooling_blocks(pooling: str) -> tuple:
    """Landmark blocks over which Weiszfeld distances are pooled: the schema blocks, or none."""
    if pooling == "contour":
        return SCHEMA.blocks
    if pooling == "landmark":
        return ()
    raise ValueError(f"pooling must be one of {POOLINGS}, not {pooling!r}")


def weighted_geometric_median(X, w, blocks=SCHEMA.blocks, iters: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Weighted geometric median of M candidate configurations, landmark by landmark.

    X is (M, ..., n_landmarks, 3), w is (M, n_landmarks) or broadcastable to X.shape[:-1]. Weiszfeld
    iterations start from the weighted mean; with blocks, the distance of a candidate is its RMS distance over
    each block.
    """
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    if w.ndim == 2 and X.ndim > 3:
        w = w.reshape(w.shape[0], *([1] * (X.ndim - 3)), w.shape[1])
    w = np.broadcast_to(w, X.shape[:-1])
    x = (w[..., None] * X).sum(0) / w.sum(0)[..., None]
    for _ in range(iters):
        d = np.linalg.norm(X - x[None], axis=-1)
        for a, b in blocks or ():
            d[..., a:b] = np.sqrt((d[..., a:b] ** 2).mean(-1, keepdims=True))
        coef = w / np.maximum(d, 1e-9)
        coef = coef / coef.sum(0, keepdims=True)
        nx = (coef[..., None] * X).sum(0)
        if np.max(np.abs(nx - x)) < tol:
            return nx
        x = nx
    return x


def family_weights(families) -> np.ndarray:
    """1 / (number of sources of the family) for every source, so that every family counts equally."""
    families = list(families)
    return np.array([1.0 / families.count(f) for f in families])


def reliability_weights(errors, families, p: float) -> np.ndarray:
    """Family weight times error^-p, normalised per landmark; errors (M, n_landmarks) in mm."""
    W = family_weights(families)[:, None] * np.maximum(np.asarray(errors, float), 1e-6) ** (-p)
    return W / W.sum(0, keepdims=True)


@dataclass
class Combination:
    sources: list[str]
    families: list[str]
    p: float
    pooling: str
    weights: np.ndarray                 # (M, n_landmarks), normalised per landmark
    errors: np.ndarray                  # (M, n_landmarks), mean error on the ears the weights come from
    scores: dict = field(default_factory=dict)   # (p, pooling) -> leave-one-fold-out error on those ears, mm

    @property
    def blocks(self) -> tuple:
        return pooling_blocks(self.pooling)

    def apply(self, X) -> np.ndarray:
        """Combined points of candidate configurations X (M, ..., n_landmarks, 3)."""
        return weighted_geometric_median(X, self.weights, self.blocks)


def fit_combination(S, G, fold, sources, families, p_grid=P_GRID, poolings=POOLINGS) -> Combination:
    """Combination estimated on a set of ears.

    S (M, n, n_landmarks, 3) predictions of the sources, G (n, n_landmarks, 3) labels, `fold` (n,) the fold of
    every ear. p and the pooling are chosen by leave-one-fold-out over the folds present: the weights estimated
    on all but one fold combine that fold, and the candidate with the lowest mean error over the ears wins (the
    first one on a tie). The weights are then estimated on all the ears given.
    """
    S, G, fold = np.asarray(S, float), np.asarray(G, float), np.asarray(fold)
    D = np.linalg.norm(S - G[None], axis=-1)                      # (M, n, n_landmarks)
    groups = sorted(set(fold.tolist()))
    candidates = [(float(p), pooling) for p in p_grid for pooling in poolings]
    scores = {}
    if len(candidates) > 1:
        if len(groups) < 2:
            raise ValueError("choosing p and the pooling needs ears of at least two folds")
        for p, pooling in candidates:
            err = np.empty(len(fold))
            for j in groups:
                tr, te = fold != j, fold == j
                W = reliability_weights(D[:, tr].mean(1), families, p)
                Y = weighted_geometric_median(S[:, te], W, pooling_blocks(pooling))
                err[te] = np.linalg.norm(Y - G[te], axis=-1).mean(-1)
            scores[(p, pooling)] = float(err.mean())
        p, pooling = min(scores, key=scores.get)
    else:
        p, pooling = candidates[0]
    E = D.mean(1)
    W = reliability_weights(E, families, p)
    return Combination(list(sources), list(families), p, pooling, W, E, scores)


def cross_validated_combination(S, names, sources, families, label_fn, p_grid=P_GRID,
                                poolings=POOLINGS) -> tuple[np.ndarray, dict[int, Combination]]:
    """Out-of-fold combination: for every fold k, the combination is fitted inside folds.guard(k) on the ears
    of the other folds and applied to the ears of fold k. `label_fn(ear)` returns the label of an ear and is
    called for training ears only. Returns the combined points (n, n_landmarks, 3) and the fitted
    combinations."""
    S = np.asarray(S, float)
    names = np.asarray(names)
    fold = np.array([folds.fold_of_ear(str(n)) for n in names])
    out = np.full(S.shape[1:], np.nan)
    fitted = {}
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        if not tr.any():
            raise ValueError(f"fold {k}: no ear of another fold to estimate the combination from")
        with folds.guard(k):
            G = np.stack([label_fn(str(n)) for n in names[tr]])
            c = fit_combination(S[:, tr], G, fold[tr], sources, families, p_grid, poolings)
        out[te] = c.apply(S[:, te])
        fitted[k] = c
    return out, fitted


class _Member:
    """The models of one member, each with its weight in the member mean and its canonical reference."""

    def __init__(self, name: str, meta: dict, directory: Path, device) -> None:
        self.name = name
        self.family = meta["family"]
        self.cfg = model_config(meta["recipe"])
        self.models = []
        for entry in meta["models"]:
            ck = load_checkpoint(directory / entry["file"])
            net = LandmarkDiffusionNet(self.cfg)
            net.load_state_dict(ck["state"])
            self.models.append((net.to(device).eval(), float(entry["weight"]), ck.get("canon_ref")))
        if not self.models:
            raise FileNotFoundError(f"no model for member {name} in {directory}")


class SurfaceEnsemble:
    """The members of a bundle, run on shared operators; refuses a bundle made for another schema.

    Meshes, priors and predictions are in the canonical frame of the ear cache (`crop.EarCrop.mesh`).
    """

    def __init__(self, bundle_dir=None, device="cpu", members=None) -> None:
        self.dir = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
        meta = json.loads((self.dir / "config.json").read_text())
        if meta.get("schema") != SCHEMA.name:
            raise ValueError(f"{self.dir}: bundle of schema {meta.get('schema')}, expected {SCHEMA.name}")
        with np.load(self.dir / "tables.npz") as t:
            if str(t["schema"]) != SCHEMA.name:
                raise ValueError(f"{self.dir}/tables.npz: schema {t['schema']}, expected {SCHEMA.name}")
            self.sources = [str(s) for s in t["sources"]]
            self.weights = np.asarray(t["weights"], float)
        self.meta = meta
        self.blocks = pooling_blocks(meta["pooling"])
        self.device = torch.device(device)
        self.members = [_Member(n, m, self.dir / n, self.device) for n, m in meta["members"].items()
                        if members is None or n in members]
        if not self.members:
            raise ValueError(f"{self.dir}: no member selected")
        self.k_eig = max(m.cfg.k_eig for m in self.members)

    def shared(self, mesh: trimesh.Trimesh) -> tuple:
        """Operators, normals and curvature of the mesh, computed once for all members."""
        return operator_tensors(compute_operators(mesh, k_eig=self.k_eig), self.device, self.k_eig)

    @torch.no_grad()
    def _run(self, mb: _Member, shared: tuple, prior_np: np.ndarray) -> np.ndarray:
        ops0, normals0, curv = shared
        k = mb.cfg.k_eig
        ops0 = {**ops0, "evals": ops0["evals"][:k], "evecs": ops0["evecs"][:, :k]}
        outs, ws = [], []
        for net, w, ref in mb.models:
            ops, normals = ops0, normals0
            prior = torch.as_tensor(prior_np, dtype=torch.float32, device=self.device)
            R = c = None
            if ref is not None:
                R = canonical_rotation(prior_np, ref)
                c = ops0["xyz"].double().mean(0).cpu().numpy()
                Rt = torch.as_tensor(R, dtype=torch.float32, device=self.device)
                ct = torch.as_tensor(c, dtype=torch.float32, device=self.device)[None]
                ops = {**ops0, "xyz": (ops0["xyz"] - ct) @ Rt.T + ct}
                prior = (prior - ct) @ Rt.T + ct
                normals = normals0 @ Rt.T
            feats = input_features(ops["xyz"], normals, curv, prior, mb.cfg.prior_sigma, mb.cfg.uses_prior)
            pos = net.predict(feats, ops, prior).cpu().numpy().astype(float)
            if not np.isfinite(pos).all():
                continue
            outs.append(pos if R is None else (pos - c) @ R + c)
            ws.append(w)
        if not outs:
            return np.asarray(prior_np, float)
        return np.average(np.stack(outs), axis=0, weights=np.asarray(ws, float))

    def member_predictions(self, mesh: trimesh.Trimesh, prior, resampler: contours.Resampler | None = None,
                           shared: tuple | None = None) -> dict[str, np.ndarray]:
        """Source name -> (n_landmarks, 3): every member refined on the surface, and the prior if it is a
        source of the combination."""
        prior = np.asarray(prior, float)
        shared = shared if shared is not None else self.shared(mesh)
        out = {mb.name: contours.refine(self._run(mb, shared, prior), mesh, resampler) for mb in self.members}
        if PRIOR_SOURCE in self.sources:
            out[PRIOR_SOURCE] = prior
        return out

    def combine(self, preds: dict) -> np.ndarray:
        idx = [i for i, s in enumerate(self.sources) if s in preds]
        if not idx:
            raise ValueError("no source of the combination among the predictions")
        X = np.stack([preds[self.sources[i]] for i in idx])
        w = self.weights[idx]
        return weighted_geometric_median(X, w / w.sum(0, keepdims=True), self.blocks)

    def predict(self, mesh: trimesh.Trimesh, prior, resampler: contours.Resampler | None = None) -> np.ndarray:
        """Surface-line landmarks of one ear, refined on its surface with `resampler`."""
        return contours.refine(self.combine(self.member_predictions(mesh, prior, resampler)), mesh, resampler)
