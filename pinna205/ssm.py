"""Dense statistical shape model of the pinna surface, and its fit to an unlabelled ear.

The registered training ears share the topology of the template, so PCA over their stacked vertex coordinates
gives a linear space of ear surfaces. A free-form deformation fitted to a new surface leaves the position along
the surface undetermined and slides along the ridges while matching the surface well. The model carries the
correspondence learned from the annotated ears, so a good surface fit within it also places the landmarks.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import curvature
from .shape import IDENTITY, Rigid, procrustes

FIRST_STAGES = (10, 20, 40)    # components released before the whole model


@dataclass
class DenseSSM:
    """PCA over registered ear surfaces that share one topology."""
    mean: np.ndarray          # (V, 3)
    components: np.ndarray    # (K, 3 V)
    variance: np.ndarray      # (K,)
    faces: np.ndarray         # (F, 3)

    @property
    def n_vertices(self) -> int:
        return len(self.mean)

    @property
    def n_components(self) -> int:
        return len(self.components)

    @classmethod
    def fit(cls, vertex_sets, faces, n_components: int) -> "DenseSSM":
        """PCA of `vertex_sets` (n_ears, V, 3), already aligned to a common frame.

        n ears span at most n - 1 directions around their mean, so asking for more components is an error rather
        than a model padded with noise.
        """
        flat = np.asarray(vertex_sets, float).reshape(len(vertex_sets), -1)
        if not 0 < n_components < len(flat):
            raise ValueError(f"{len(flat)} ears support 1 to {len(flat) - 1} components, not {n_components}")
        mean = flat.mean(axis=0)
        _, singular, vt = np.linalg.svd(flat - mean, full_matrices=False)
        return cls(mean=mean.reshape(-1, 3), components=vt[:n_components],
                   variance=singular[:n_components] ** 2 / (len(flat) - 1), faces=np.asarray(faces, np.int64))

    def decode(self, coeffs) -> np.ndarray:
        """Vertices of the given leading coefficients, in the model frame."""
        c = np.asarray(coeffs, float)
        return (self.mean.reshape(-1) + c @ self.components[:len(c)]).reshape(-1, 3)

    def encode(self, vertices) -> np.ndarray:
        """Coefficients of a vertex set given in the model frame."""
        return self.components @ (np.asarray(vertices, float).reshape(-1) - self.mean.reshape(-1))

    def mesh(self, coeffs=None) -> trimesh.Trimesh:
        v = self.mean if coeffs is None else self.decode(coeffs)
        return trimesh.Trimesh(vertices=v, faces=self.faces, process=False)

    def to_arrays(self) -> dict:
        return {"mean": self.mean, "components": self.components, "variance": self.variance,
                "faces": self.faces}

    @classmethod
    def from_arrays(cls, d) -> "DenseSSM":
        return cls(mean=np.asarray(d["mean"], float), components=np.asarray(d["components"], float),
                   variance=np.asarray(d["variance"], float), faces=np.asarray(d["faces"], np.int64))


@dataclass(frozen=True)
class FitConfig:
    """Schedule of the fit of the model to an unlabelled surface."""
    stages: tuple[int, ...] | None = None   # components released per stage; None: FIRST_STAGES, then all
    iterations_per_stage: int = 12
    regularization: float = 1.0      # weight of the Mahalanobis prior that pulls unsupported modes to the mean
    max_distance: float = 8.0        # mm; farther correspondences are dropped
    normal_threshold: float = 0.3    # cosine; correspondences whose normals disagree more are dropped
    clamp_sigma: float = 3.0         # coefficients are kept within this many standard deviations
    update_pose: bool = True         # re-estimate the rigid pose along with the shape
    # A scale in the pose as well. A point-to-point residual barely penalises a model smaller than the ear: the
    # surface beyond the model has no model vertex claiming it. A scale gives the fit a direct size degree of
    # freedom, estimated from the matched pairs rather than only through the shape modes.
    pose_scale: bool = False
    # Weight of curvature agreement in the choice of correspondences. Position alone leaves the direction along
    # the surface free; curvature tells a crest of the helix from the flat beside it.
    curvature_weight: float = 8.0
    curvature_neighbours: int = 12   # candidates per vertex when curvature is used

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> "FitConfig":
        d = json.loads(text)
        d["stages"] = None if d["stages"] is None else tuple(d["stages"])
        return cls(**d)


def fit_stages(n_components: int, stages=None) -> tuple[int, ...]:
    """Number of components of every stage: by default 10, 20, 40 and then the whole model, clipped to the model
    and without repeats. Releasing coarse modes first keeps the early, poorly matched iterations from fitting
    detail to wrong correspondences."""
    wanted = (*FIRST_STAGES, n_components) if stages is None else stages
    out: list[int] = []
    for k in wanted:
        k = min(int(k), n_components)
        if k > 0 and k not in out:
            out.append(k)
    return tuple(out)


def _vertex_normals(vertices, faces) -> np.ndarray:
    return np.asarray(trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals)


def fit_to_mesh(model: DenseSSM, target: trimesh.Trimesh, config: FitConfig | None = None,
                initial: Rigid | None = None, model_curvature=None,
                target_curvature=None) -> tuple[np.ndarray, Rigid]:
    """Coefficients and pose of the model fitted to a target surface; no label is involved.

    The fitted surface in the frame of the target is `pose.apply(model.decode(coeffs))`. `model_curvature` is
    the expected curvature feature at every model vertex (learned from the training ears); with a positive
    `curvature_weight` the correspondences prefer target points of matching curvature, which keeps the fit
    from sliding along a ridge. `target_curvature` is computed when not given; callers that fit an ear
    repeatedly pass a cached copy.
    """
    cfg = config or FitConfig()
    pose = initial or IDENTITY
    tree = cKDTree(target.vertices)
    target_vertices = np.asarray(target.vertices)
    target_normals = np.asarray(target.vertex_normals)
    use_curvature = cfg.curvature_weight > 0 and model_curvature is not None
    if use_curvature and target_curvature is None:
        target_curvature = curvature.curvature_feature(target)

    coeffs = np.zeros(model.n_components)
    current = pose.apply(model.mean)
    rows = np.arange(model.n_vertices)
    for k in fit_stages(model.n_components, cfg.stages):
        basis = model.components[:k]
        sigma2 = np.maximum(model.variance[:k], 1e-12)
        limit = cfg.clamp_sigma * np.sqrt(sigma2)
        for _ in range(cfg.iterations_per_stage):
            if use_curvature:
                dist, cand = tree.query(current, k=cfg.curvature_neighbours)
                cost = dist + cfg.curvature_weight * np.abs(target_curvature[cand] - model_curvature[:, None])
                pick = np.argmin(cost, axis=1)
                idx, distance = cand[rows, pick], dist[rows, pick]
            else:
                distance, idx = tree.query(current)
            w = (distance < cfg.max_distance).astype(float)
            if cfg.normal_threshold > 0:
                agree = np.einsum("ij,ij->i", _vertex_normals(current, model.faces), target_normals[idx])
                w *= agree > cfg.normal_threshold
            if w.sum() < 10:
                break
            # solve in the model frame: undo the pose on the matched target points
            residual = (pose.inverse().apply(target_vertices[idx]) - model.mean).reshape(-1)
            A = basis * np.repeat(w, 3)
            lhs = A @ basis.T + np.diag(cfg.regularization / sigma2)
            coeffs[:k] = np.clip(np.linalg.solve(lhs, A @ residual), -limit, limit)
            coeffs[k:] = 0.0
            shape_now = model.decode(coeffs)
            if cfg.update_pose:
                good = w > 0
                pose = procrustes(shape_now[good], target_vertices[idx][good], allow_scale=cfg.pose_scale)
            current = pose.apply(shape_now)
    return coeffs, pose
