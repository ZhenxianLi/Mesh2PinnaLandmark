"""Per-ear tensors of the surface line: operators, input features, targets and the stage-A prior.

The prior is the out-of-fold prediction of stage A (PRIOR_FILE), so a network learns to correct the errors that
stage A makes on ears it has not seen, not the smaller ones it makes on its own training ears. Everything is in
the canonical frame of the ear cache (right ears mirrored into the frame of a left ear, mm). Members of the
canonical-pose families further rotate every ear about its centroid so that its prior matches a reference
shape; the reference is estimated on the training ears of the fold, and the rotation is undone before a
prediction leaves this module.

Also here: the repair of failed priors with the image line, and the synthetic pool used for pretraining.
"""
from __future__ import annotations

import json
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import contours, folds, io
from ..config import CACHE_DIR
from ..earset import EAR_CACHE, EarSet
from ..schema import SCHEMA
from ..shape import generalized_procrustes, procrustes
from .model import POSITION_SCALE, heatmaps
from .operators import SurfaceOperators

OPS_DIR = CACHE_DIR / "operators"
PRIOR_FILE = CACHE_DIR / "oof_prior.npz"
SYNTHETIC_DIR = CACHE_DIR / "synthetic"
POOL_MANIFEST = "pool.json"


@dataclass
class AugmentConfig:
    """Augmentation that needs no new eigensolve.

    The masses and the Laplacian spectrum are intrinsic: a rigid motion of the mesh leaves them unchanged. The
    gradient operators hold components in the tangent frame of each vertex, which moves with the surface, so
    they do not change either. Only positions and normals are extrinsic, so rotating an ear costs a matrix
    product. Translating the whole ear is absent on purpose: the position channel is centred and the prior
    bumps depend only on distances, so it would change nothing.

    Scaling is not an isometry, but its effect on the operators is known in closed form. Cotangent weights are
    angles, so L does not change, while the lumped masses grow as s^2; from L phi = lambda M phi it follows that
    lambda -> lambda / s^2 and that the mass-normalised eigenvectors go as phi -> phi / s. The tangent gradient
    solves g . e = df over edges e -> s e, so g -> g / s. The curvature feature is standardised over the mesh
    and does not change. `scale_ops` applies exactly these corrections.

    The prior perturbations move the prior against a fixed mesh and target, so that the network meets
    misplaced priors in training as it does at test time.
    """
    ear_rotation_deg: float = 0.0        # rotate mesh, prior and target together, up to this angle
    ear_scale: float = 0.0               # scale mesh, prior and target by 1 +/- this fraction
    prior_rotation_deg: float = 0.0      # rotate the prior alone about its centroid
    prior_translation_mm: float = 0.0    # translate the prior alone (Gaussian, per axis)
    prior_noise_mm: float = 0.0          # independent Gaussian jitter of every prior landmark

    def active(self) -> bool:
        return any([self.ear_rotation_deg, self.ear_scale, self.prior_rotation_deg,
                    self.prior_translation_mm, self.prior_noise_mm])


def random_rotation(max_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotation about a uniformly random axis by an angle drawn uniformly in [0, max_deg]."""
    if max_deg <= 0:
        return np.eye(3)
    axis = rng.normal(size=3)
    axis /= max(np.linalg.norm(axis), 1e-12)
    angle = np.radians(rng.uniform(0.0, max_deg))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def to_sparse(m, device) -> torch.Tensor:
    coo = m.tocoo()
    idx = torch.as_tensor(np.vstack([coo.row, coo.col]).astype(np.int64))
    val = torch.as_tensor(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, coo.shape, check_invariants=False).coalesce().to(device)


def operator_tensors(op: SurfaceOperators, device, k_eig: int) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """(ops, normals, curvature) of a mesh as float32 tensors; ops holds the positions, masses, the first
    k_eig eigenpairs and the gradient operators."""
    k = min(k_eig, op.k)

    def t(a):
        return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=device)

    ops = {"xyz": t(op.vertices), "mass": t(op.mass), "evals": t(op.eigenvalues[:k]),
           "evecs": t(op.eigenvectors[:, :k]), "grad_x": to_sparse(op.grad_x, device),
           "grad_y": to_sparse(op.grad_y, device)}
    return ops, t(op.normals), t(op.curvature)[:, None]


def scale_ops(ops: dict, s: float, centre=None) -> dict:
    """The operators of the mesh scaled by s about `centre` (default: the vertex centroid), in closed form."""
    xyz = ops["xyz"]
    c = xyz.mean(0, keepdim=True) if centre is None else centre
    return {**ops, "xyz": (xyz - c) * s + c, "mass": ops["mass"] * (s * s), "evals": ops["evals"] / (s * s),
            "evecs": ops["evecs"] / s, "grad_x": ops["grad_x"] * (1.0 / s), "grad_y": ops["grad_y"] * (1.0 / s)}


def input_features(xyz, normals, curv, prior, prior_sigma: float, use_prior: bool) -> torch.Tensor:
    """The input channels: centred position, normal, curvature and, when used, one bump per prior landmark."""
    channels = [(xyz - xyz.mean(0, keepdim=True)) / POSITION_SCALE, normals, curv]
    if use_prior:
        channels.append(heatmaps(prior, xyz, prior_sigma))
    return torch.cat(channels, dim=1)


def canonical_reference(shapes) -> np.ndarray:
    """Procrustes mean (rotation and translation) of a set of landmark configurations, centred and of unit norm.

    It fixes the common orientation of the canonical pose; built from the priors of the training ears of a fold
    (out-of-fold predictions, not labels), or of all ears for the model trained on all folds.
    """
    _, mean = generalized_procrustes(np.asarray(shapes, float))
    ref = mean - mean.mean(axis=0)
    return ref / np.linalg.norm(ref)


def canonical_rotation(prior, ref) -> np.ndarray:
    """Rotation R that takes the centred prior onto the reference: (prior - mean) @ R.T ~ ref."""
    p = np.asarray(prior, float)
    return procrustes(p - p.mean(axis=0), ref).rotation


@dataclass
class EarSample:
    name: str
    ops: dict                     # tensors: xyz, mass, evals, evecs, grad_x, grad_y
    features: torch.Tensor        # (V, in_channels)
    target: torch.Tensor          # (n_landmarks, 3), in the frame of `ops`
    prior: torch.Tensor           # (n_landmarks, 3), in the frame of `ops`
    canon: tuple | None = None    # (R, centre) of the canonical pose, None in the frame of the ear cache


class EarTensorSet:
    """Tensors of a set of cached ears, built on demand and kept in an LRU cache.

    Operators come from OPS_DIR (`scripts/surface/build_operators.py`), meshes and labels from the ear cache.
    Every access to a label is reported to the fold guard, also when the sample comes from the LRU cache, so a
    training loop run inside `folds.guard(k)` cannot touch an ear of fold k unnoticed.
    """

    def __init__(self, names, priors: dict, device="cpu", *, k_eig: int = 128, prior_sigma: float = 1.5,
                 use_prior: bool = True, augment: AugmentConfig | None = None, canon_ref=None,
                 cache_size: int = 110, cache_device=None, ops_dir=OPS_DIR, ear_cache=EAR_CACHE) -> None:
        self.names = list(names)
        missing = [n for n in self.names if n not in priors]
        if missing:
            raise KeyError(f"no prior for {len(missing)} ears (first {missing[0]})")
        self.ears = EarSet(ear_cache, ears=self.names)
        self.priors = {n: np.asarray(priors[n], float) for n in self.names}
        self.device = torch.device(device)
        self.cache_device = torch.device(cache_device) if cache_device else self.device
        self.k_eig, self.prior_sigma, self.use_prior = k_eig, prior_sigma, use_prior
        self.augment = augment or AugmentConfig()
        self.canon_ref = None if canon_ref is None else np.asarray(canon_ref, float)
        self.ops_dir = Path(ops_dir)
        self.cache_size = cache_size
        self._cache: OrderedDict[str, EarSample] = OrderedDict()

    def __len__(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def get(self, i: int) -> EarSample:
        name = self.names[i]
        s = self._cache.get(name)
        if s is None:
            s = self._load(i)
            self._cache[name] = s
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(name)
            folds.label_access(name)
        return self._staged(s)

    def _load(self, i: int) -> EarSample:
        name, ear = self.names[i], self.ears[i]
        op = SurfaceOperators.load(self.ops_dir / f"{name}.npz")
        v = ear.vertices
        if len(op.vertices) != len(v) or not np.allclose(op.vertices[:16], v[:16], atol=1e-4):
            raise ValueError(f"operators of {name} do not belong to the cached mesh; rebuild them")
        dev = self.cache_device
        ops, normals, curv = operator_tensors(op, dev, self.k_eig)
        xyz = ops["xyz"]
        prior = torch.as_tensor(self.priors[name], dtype=torch.float32, device=dev)
        target = torch.as_tensor(ear.landmarks, dtype=torch.float32, device=dev)
        canon = None
        if self.canon_ref is not None:
            R = canonical_rotation(self.priors[name], self.canon_ref)
            c = op.vertices.astype(float).mean(axis=0)
            Rt = torch.as_tensor(R, dtype=torch.float32, device=dev)
            ct = torch.as_tensor(c, dtype=torch.float32, device=dev)[None]
            xyz, prior, target = [(p - ct) @ Rt.T + ct for p in (xyz, prior, target)]
            normals = normals @ Rt.T
            ops = {**ops, "xyz": xyz}
            canon = (R, c)
        features = input_features(xyz, normals, curv, prior, self.prior_sigma, self.use_prior)
        return EarSample(name, ops, features, target, prior, canon)

    def _staged(self, s: EarSample) -> EarSample:
        """The sample on the compute device; a no-op when the cache lives there."""
        if self.cache_device == self.device:
            return s
        d = self.device
        return EarSample(s.name, {k: v.to(d, non_blocking=True) for k, v in s.ops.items()},
                         s.features.to(d, non_blocking=True), s.target.to(d, non_blocking=True),
                         s.prior.to(d, non_blocking=True), s.canon)

    def augmented(self, i: int, rng: np.random.Generator) -> EarSample:
        """A randomly perturbed view of ear i; the cached sample is never modified."""
        base = self.get(i)
        aug = self.augment
        if not aug.active():
            return base
        dev = self.device
        ops, xyz, prior, target = base.ops, base.ops["xyz"], base.prior, base.target
        normals, curv = base.features[:, 3:6], base.features[:, 6:7]
        if aug.ear_rotation_deg > 0:
            rot = torch.as_tensor(random_rotation(aug.ear_rotation_deg, rng), dtype=torch.float32, device=dev)
            c = xyz.mean(0, keepdim=True)
            xyz, prior, target = [(p - c) @ rot.T + c for p in (xyz, prior, target)]
            normals = normals @ rot.T
            ops = {**ops, "xyz": xyz}
        if aug.ear_scale > 0:
            s = float(1.0 + rng.uniform(-aug.ear_scale, aug.ear_scale))
            c = xyz.mean(0, keepdim=True)
            ops = scale_ops(ops, s, c)
            xyz = ops["xyz"]
            prior, target = (prior - c) * s + c, (target - c) * s + c
        if aug.prior_rotation_deg > 0 or aug.prior_translation_mm > 0:
            rot = torch.as_tensor(random_rotation(aug.prior_rotation_deg, rng), dtype=torch.float32, device=dev)
            shift = torch.as_tensor(rng.normal(scale=aug.prior_translation_mm, size=3), dtype=torch.float32,
                                    device=dev)
            c = prior.mean(0, keepdim=True)
            prior = (prior - c) @ rot.T + c + shift
        if aug.prior_noise_mm > 0:
            prior = prior + torch.as_tensor(rng.normal(scale=aug.prior_noise_mm, size=tuple(prior.shape)),
                                            dtype=torch.float32, device=dev)
        features = input_features(xyz, normals, curv, prior, self.prior_sigma, self.use_prior)
        return EarSample(base.name, ops, features, target, prior, base.canon)

    @staticmethod
    def uncanon(sample: EarSample, points) -> np.ndarray:
        """Points of the sample's frame mapped back into the frame of the ear cache."""
        p = np.asarray(points.detach().cpu().numpy() if torch.is_tensor(points) else points, float)
        if sample.canon is None:
            return p
        R, c = sample.canon
        return (p - c) @ R + c

    @torch.no_grad()
    def predict(self, model, indices, resampler: contours.Resampler | None = None) -> dict[str, np.ndarray]:
        """Predictions of `model` for the ears at `indices`, in the frame of the ear cache, refined on the
        surface with `resampler`; a non-finite prediction falls back to the prior."""
        was_training = model.training
        model.eval()
        out = {}
        for i in indices:
            s = self.get(i)
            pos = model.predict(s.features, s.ops, s.prior)
            if not torch.isfinite(pos).all():
                pos = s.prior
            out[self.names[i]] = contours.refine(self.uncanon(s, pos), self.ears[i].mesh, resampler)
        model.train(was_training)
        return out


def fit_resampler(policy: str, ears, ear_cache=EAR_CACHE) -> contours.Resampler:
    """The resampling policy, with its positions learned from the labels of `ears` for "learned". Called inside
    folds.guard(k) with the training ears of fold k."""
    labels = EarSet(ear_cache, ears=list(ears)).landmarks() if policy == "learned" else None
    return contours.Resampler.fit(policy, labels)


def load_priors(path=PRIOR_FILE) -> dict[str, np.ndarray]:
    """Stage-A predictions keyed by ear, canonical frame, checked for schema and folds by `io.load_preds`."""
    d = io.load_preds(path)
    return {n: np.asarray(p, float) for n, p in zip(d["names"], d["points"])}


@dataclass
class Repair:
    points: np.ndarray            # (n, n_landmarks, 3) repaired priors
    replaced: np.ndarray          # (n,) per ear, or (n, n_landmarks) per landmark
    disagreement: np.ndarray      # same shape as `replaced`, mm
    tau: dict                     # fold -> threshold applied to the ears of that fold, mm
    tau_all: float                # threshold from all ears, for the model trained on all folds


def disagreement(prior, image, unit: str = "ear") -> np.ndarray:
    """Distance between two estimates, per landmark or averaged over the landmarks of every ear."""
    d = np.linalg.norm(np.asarray(prior, float) - np.asarray(image, float), axis=-1)
    if unit == "ear":
        return d.mean(axis=-1)
    if unit == "landmark":
        return d
    raise ValueError(f"unit must be ear or landmark, not {unit!r}")


def repair_threshold(values, k_mad: float = 5.0) -> float:
    """Median plus k_mad times the (unscaled) median absolute deviation of the values."""
    v = np.asarray(values, float).ravel()
    if not len(v):
        raise ValueError("no values to set a threshold from")
    med = float(np.median(v))
    return med + k_mad * float(np.median(np.abs(v - med)))


def repair_priors(names, prior, image, k_mad: float = 5.0, unit: str = "ear") -> Repair:
    """Replace a prior by the image-line estimate where the two disagree by more than tau.

    Stage A and the image line are independent estimators, so a large disagreement flags a failed fit without
    looking at any label. For the ears of fold k, tau is set on the disagreements of the ears of the other
    folds, inside `folds.guard(k)`; `tau_all` uses every ear. With unit "ear" a whole prior is replaced when the
    mean distance of the ear exceeds tau, with unit "landmark" single landmarks are.
    """
    P, Q = np.asarray(prior, float), np.asarray(image, float)
    if P.shape != Q.shape or P.shape[1:] != (SCHEMA.n_landmarks, 3) or len(P) != len(names):
        raise ValueError(f"shapes {P.shape} and {Q.shape} for {len(names)} ears")
    fold = np.array([folds.fold_of_ear(n) for n in names])
    d = disagreement(P, Q, unit)
    replaced = np.zeros(d.shape, bool)
    tau = {}
    for k in sorted(set(fold.tolist())):
        with folds.guard(k):
            tau[k] = repair_threshold(d[fold != k], k_mad)
        replaced[fold == k] = d[fold == k] > tau[k]
    out = P.copy()
    out[replaced] = Q[replaced]          # whole ears, or single landmarks
    return Repair(out, replaced, d, tau, repair_threshold(d, k_mad))


def pool_dir(fold: int | None) -> Path:
    """Default directory of the synthetic pool of a fold; None for the pool built from all ears."""
    return SYNTHETIC_DIR / ("final" if fold is None else f"fold{fold}")


def write_pool_manifest(directory, fold: int | None, count: int, k_eig: int, **info) -> None:
    """pool.json of a synthetic pool. `fold` is the held-out fold whose training ears built the pool (None:
    all ears); pretraining for fold k refuses a pool built for another fold."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA.name, "fold": -1 if fold is None else int(fold), "count": int(count),
           "k_eig": int(k_eig), **info}
    (directory / POOL_MANIFEST).write_text(json.dumps(doc, indent=1))


def write_synthetic_sample(path, operators: SurfaceOperators, landmarks, prior) -> None:
    """One synthetic ear: its operators plus its exact landmarks and the stage-A prediction made for it."""
    L, P = np.asarray(landmarks, float), np.asarray(prior, float)
    if L.shape != (SCHEMA.n_landmarks, 3) or P.shape != L.shape:
        raise ValueError(f"landmarks {L.shape}, prior {P.shape}")
    operators.save(path, landmarks=L.astype(np.float32), prior=P.astype(np.float32), schema=SCHEMA.name)


class SyntheticTensorSet:
    """The synthetic pool of one fold, as EarSample objects.

    Pool format (written by `write_pool_manifest` and `write_synthetic_sample`):
        <pool>/pool.json   {"schema": schema name, "fold": held-out fold (-1: built from all ears),
                            "count": number of samples, "k_eig": stored eigenpairs, ...free fields}
        <pool>/s<NNNNN>.npz, one synthetic ear each, canonical frame, mm, float32 unless stated:
            the fields of SurfaceOperators.save: vertices (V, 3), faces (F, 3) int32, mass (V,),
            eigenvalues (k,), eigenvectors (V, k), gx_/gy_data, gx_/gy_indices, gx_/gy_indptr (CSR of the
            tangent gradients), normals (V, 3), frames (V, 2, 3), curvature (V,);
            landmarks (n_landmarks, 3), the exact landmarks of the synthetic ear;
            prior (n_landmarks, 3), the stage-A prediction for it, made with the stage-A model of the fold;
            schema, the schema name.
    Everything the pool is built from (shape model, residuals, stage-A model) must come from the training ears
    of its fold. A sample that cannot be read (a generator killed mid-write) is skipped for the next one.
    """

    def __init__(self, directory, device="cpu", *, fold: int | None = None, k_eig: int = 128,
                 prior_sigma: float = 1.5, cache_size: int = 8) -> None:
        self.dir = Path(directory)
        doc = json.loads((self.dir / POOL_MANIFEST).read_text())
        if doc.get("schema") != SCHEMA.name:
            raise ValueError(f"{self.dir}: schema {doc.get('schema')}, expected {SCHEMA.name}")
        want = -1 if fold is None else int(fold)
        if int(doc.get("fold", -2)) != want:
            raise ValueError(f"{self.dir} was built for fold {doc.get('fold')}, not {want}")
        self.manifest = doc
        self.device = torch.device(device)
        self.k_eig, self.prior_sigma = k_eig, prior_sigma
        self.files = sorted(self.dir.glob("s*.npz"))
        self.cache_size = cache_size
        self._cache: OrderedDict[int, EarSample] = OrderedDict()

    def __len__(self) -> int:
        return len(self.files)

    def get(self, i: int, _tries: int = 0) -> EarSample:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        try:
            with np.load(self.files[i]) as z:
                d = {k: z[k] for k in z.files}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            if _tries >= len(self.files):
                raise
            return self.get((i + 1) % len(self.files), _tries + 1)
        if str(d.get("schema")) != SCHEMA.name:
            raise ValueError(f"{self.files[i]}: schema {d.get('schema')}")
        ops, normals, curv = operator_tensors(SurfaceOperators.from_arrays(d), self.device, self.k_eig)
        prior = torch.as_tensor(d["prior"], dtype=torch.float32, device=self.device)
        target = torch.as_tensor(d["landmarks"], dtype=torch.float32, device=self.device)
        features = input_features(ops["xyz"], normals, curv, prior, self.prior_sigma, True)
        s = EarSample(self.files[i].stem, ops, features, target, prior)
        self._cache[i] = s
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return s
