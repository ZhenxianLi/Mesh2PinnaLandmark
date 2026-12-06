"""Stage A: the recipe that trains it, fold by fold, and the stand-alone estimator.

Stage A puts a template ear into correspondence with every training ear (landmark-constrained non-rigid ICP),
builds a dense shape model from the registered ears, and predicts an unseen ear by fitting that model to its
surface (`pipeline`). On its own it is a complete estimator; its out-of-fold predictions are also the prior of
the surface line.

Every quantity estimated from data for fold k (template, registrations, shape model, curvature prior, corrector,
resampling fractions) comes from the training ears of fold k, inside `folds.guard(k)`. Fold -1 stands for the
model trained on all folds, which has no held-out fold.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import contours, correct, crop, curvature, folds, nicp, pipeline, ssm
from .config import CACHE_DIR, MODEL_DIR, SIDES
from .earset import EAR_CACHE, CachedEar, EarSet, cache_path
from .schema import SCHEMA
from .shape import generalized_procrustes, procrustes
from .template import EarTemplate, choose_template_index

STAGE_A_CACHE = CACHE_DIR / "stage_a"
BUNDLE_DIR = MODEL_DIR / "stage_a"
OOF_PRIOR = CACHE_DIR / "oof_prior.npz"


@dataclass(frozen=True)
class Recipe:
    """Settings of stage A; the defaults are the recipe of the experiments."""
    template_faces: int = 4000
    registration: nicp.NICPConfig = field(default_factory=lambda: nicp.NICPConfig(landmark_weight=5.0))
    components: int = 60
    gpa_iterations: int = 3
    fit: ssm.FitConfig = field(default_factory=ssm.FitConfig)
    corrector: str = "landmark"            # landmark or coefficient
    corrector_alpha: float = 3000.0


def subset_tag(frac: float, seed: int) -> str:
    """Name of a training subset of a fold (learning curves); empty for the whole training set."""
    return "" if frac >= 1.0 else f"frac{round(100 * frac):02d}_s{seed}"


def fold_dir(fold: int, subset: str = "") -> Path:
    """Template and registrations of one fold (`fold_all` for the model of all folds), or of a training subset
    of it (`subset_tag`)."""
    name = "fold_all" if fold < 0 else f"fold{fold}"
    return STAGE_A_CACHE / (f"{name}_{subset}" if subset else name)


def fold_guard(fold: int):
    """`folds.guard(fold)`; no guard for the model of all folds."""
    return contextlib.nullcontext() if fold < 0 else folds.guard(fold)


def training_ears(fold: int, frac: float = 1.0, seed: int = 0) -> list[str]:
    """Training ears of a fold, or of a share of its subjects (pinna205.folds.training_subset)."""
    return folds.training_subset(folds.ears() if fold < 0 else folds.split(fold)[0], frac, seed)


def template_path(fold: int, subset: str = "") -> Path:
    return fold_dir(fold, subset) / "template.npz"


def registration_path(fold: int, ear: str, subset: str = "") -> Path:
    return fold_dir(fold, subset) / "registered" / f"{ear}.npz"


def template_id(tpl: EarTemplate) -> str:
    """Hash of the template mesh, recorded with every registration made from it."""
    h = hashlib.sha256(np.ascontiguousarray(tpl.mesh.vertices, np.float64).tobytes())
    h.update(np.ascontiguousarray(tpl.mesh.faces, np.int64).tobytes())
    return h.hexdigest()[:16]


def save_template(fold: int, tpl: EarTemplate, subset: str = "") -> None:
    fold_dir(fold, subset).mkdir(parents=True, exist_ok=True)
    pipeline.save_npz(template_path(fold, subset), **tpl.to_arrays())


def load_template(fold: int, subset: str = "") -> EarTemplate:
    return EarTemplate.from_arrays(pipeline.load_npz(template_path(fold, subset)))


def build_template(fold: int, ears: EarSet, target_faces: int) -> EarTemplate:
    """The training ear closest to the Procrustes mean of the training labels, decimated, with its labels.

    Call inside the guard of the fold; `ears` holds its training ears.
    """
    i = choose_template_index(ears.landmarks())
    return EarTemplate.from_ear(ears[i].mesh, ears[i].landmarks, target_faces, ear=ears.names[i])


def register_ear(fold: int, ear: str, config: nicp.NICPConfig, cache_dir=EAR_CACHE, subset: str = "") -> dict:
    """Register the template of a fold to one of its training ears with the landmark term, and store the
    deformed vertices. Runs inside the guard of the fold, so only a training ear can be registered."""
    with fold_guard(fold):
        t0 = time.time()
        tpl = load_template(fold, subset)
        target = CachedEar(ear, cache_path(ear, cache_dir))
        lm_map = nicp.landmark_operator(len(tpl.mesh.vertices), tpl.mesh.faces, tpl.face_idx, tpl.bary)
        start = nicp.rigid_icp(tpl.mesh.vertices, target.mesh)
        deformed = nicp.register(tpl.mesh, target.mesh, config, target_landmarks=target.landmarks,
                                 landmark_map=lm_map, initial=start)
        residual = float(np.linalg.norm(tpl.transfer(deformed) - target.landmarks, axis=1).mean())
        _, dist, _ = target.mesh.nearest.on_surface(deformed)
        out = {"ear": ear, "landmark_residual_mm": residual, "surface_mm": float(np.abs(dist).mean()),
               "seconds": time.time() - t0}
        path = registration_path(fold, ear, subset)
        path.parent.mkdir(parents=True, exist_ok=True)
        pipeline.save_npz(path, vertices=deformed.astype(np.float32), template_id=template_id(tpl),
                          registration=json.dumps(asdict(config)), landmark_residual_mm=residual,
                          surface_mm=out["surface_mm"])
        return out


def is_registered(fold: int, ear: str, tpl: EarTemplate, config: nicp.NICPConfig, subset: str = "") -> bool:
    """Whether the registration of `ear` exists and was made from this template with these settings."""
    path = registration_path(fold, ear, subset)
    if not path.exists():
        return False
    d = pipeline.load_npz(path)
    return (str(d["template_id"]) == template_id(tpl) and "registration" in d
            and json.loads(str(d["registration"])) == json.loads(json.dumps(asdict(config))))


def load_registrations(fold: int, ears, tpl: EarTemplate, subset: str = "") -> np.ndarray:
    """Registered vertex sets (n, n_vertices, 3) of the given ears, checked against the template."""
    tid, out = template_id(tpl), []
    for e in ears:
        path = registration_path(fold, e, subset)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/stage_a/build_correspondence.py "
                                    f"--fold {fold}")
        d = pipeline.load_npz(path)
        if str(d["template_id"]) != tid:
            raise ValueError(f"{path} was registered from another template; rebuild the fold with --force")
        out.append(d["vertices"].astype(np.float64))
    return np.stack(out)


def curvature_prior(vertex_sets, faces) -> np.ndarray:
    """Expected curvature feature at every model vertex: the mean over the registered training ears,
    standardised."""
    mc = np.mean([curvature.curvature_feature(trimesh.Trimesh(vertices=v, faces=faces, process=False))
                  for v in vertex_sets], axis=0)
    return (mc - mc.mean()) / max(float(mc.std()), 1e-9)


def build_model(tpl: EarTemplate, vertex_sets, recipe: Recipe) -> pipeline.ModelBundle:
    """Shape model, canonical pose and curvature prior from registered training ears (no corrector yet)."""
    vertex_sets = np.asarray(vertex_sets, float)
    aligned, _ = generalized_procrustes(vertex_sets, iterations=recipe.gpa_iterations)
    model = ssm.DenseSSM.fit(aligned, tpl.mesh.faces, recipe.components)
    # GPA removes the pose; the heads share one frame, so where the average ear sits is worth keeping
    canonical = procrustes(model.mean, vertex_sets.mean(axis=0))
    return pipeline.ModelBundle(template=tpl, model=model, canonical_pose=canonical, fit=recipe.fit,
                                model_curvature=curvature_prior(vertex_sets, tpl.mesh.faces))


_WORKER: dict = {}


def _init_worker(parts: dict) -> None:
    _WORKER["bundle"] = pipeline.ModelBundle.from_arrays(parts)


def _fit_one(task: tuple[str, str]):
    ear, path = task
    target = CachedEar(ear, Path(path))
    t0 = time.time()
    coeffs, pose = pipeline.fit_ear(_WORKER["bundle"], target.mesh, target.curvature)
    return coeffs, pose, time.time() - t0


def fit_ears(bundle: pipeline.ModelBundle, ears: list[CachedEar], workers: int = 1):
    """Surface fits (coefficients, pose, seconds) of the given ears; meshes only, no labels."""
    tasks = [(e.ear, str(e.path)) for e in ears]
    if workers <= 1:
        _WORKER["bundle"] = bundle
        return [_fit_one(t) for t in tasks]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                             initargs=(bundle.to_arrays(),)) as pool:
        return list(pool.map(_fit_one, tasks))


def add_corrector(bundle: pipeline.ModelBundle, ears: list[CachedEar], fits, vertex_sets,
                  recipe: Recipe) -> None:
    """Learn the bias corrector from the surface fits of the training ears and their labels."""
    coeffs = np.array([c for c, _, _ in fits])
    if recipe.corrector == "landmark":
        truth = np.stack([pose.inverse().apply(e.landmarks) for e, (_, pose, _) in zip(ears, fits)])
        bundle.corrector = correct.LandmarkCorrector.fit(coeffs, truth, alpha=recipe.corrector_alpha)
    elif recipe.corrector == "coefficient":
        truth = np.array([correct.true_coefficients(bundle.model, v, pose)
                          for v, (_, pose, _) in zip(vertex_sets, fits)])
        bundle.corrector = correct.CoefficientCorrector.fit(coeffs, truth, alpha=recipe.corrector_alpha)
    else:
        raise ValueError(f"unknown corrector {recipe.corrector!r}")


def train(tpl: EarTemplate, ears: list[CachedEar], vertex_sets, recipe: Recipe,
          resampler: contours.Resampler | None = None, workers: int = 1):
    """A complete bundle from training ears with their registrations; returns (bundle, fits)."""
    bundle = build_model(tpl, vertex_sets, recipe)
    fits = fit_ears(bundle, ears, workers)
    add_corrector(bundle, ears, fits, vertex_sets, recipe)
    if resampler is not None:
        bundle.resampler = resampler
    return bundle, fits


def choose_policy(fold: int, errors: dict, ear_folds) -> str | None:
    """Resampling policy for `fold`: the lowest mean out-of-fold error over the ears of the other folds.

    `errors` maps each policy to per-ear errors aligned with `ear_folds`; ties go to the policy listed first
    (`contours.POLICIES` runs from the simplest). None when no other fold has errors.
    """
    f = np.asarray(ear_folds)
    other = f != fold
    if not other.any():
        return None
    means = {p: float(np.mean(np.asarray(e, float)[other])) for p, e in errors.items()}
    return min(means, key=means.get)


class StageA:
    """Stage A on whole heads: landmarks of the left and the right ear, each (n_landmarks, 3), head frame.

    The bundle is loaded on first use. An ear that cannot be cropped or fitted gets the mean shape of the bundle
    at the canonical pose, so the estimator always returns finite arrays of the right shape.
    """

    def __init__(self, bundle_dir=BUNDLE_DIR) -> None:
        self.bundle_dir = Path(bundle_dir)
        self._bundle: pipeline.ModelBundle | None = None

    @property
    def bundle(self) -> pipeline.ModelBundle:
        if self._bundle is None:
            self._bundle = pipeline.ModelBundle.load(self.bundle_dir)
        return self._bundle

    def fallback(self) -> np.ndarray:
        """Mean shape of the bundle at the canonical pose, canonical frame."""
        return pipeline.mean_landmarks(self.bundle)

    def predict_crop(self, ear: crop.EarCrop) -> np.ndarray:
        """Landmarks of one cropped ear, canonical frame."""
        try:
            X = np.asarray(pipeline.predict_ear(self.bundle, ear.mesh), float)
        except Exception:  # noqa: BLE001 - a failed fit falls back to the mean shape
            return self.fallback()
        return X if X.shape == (SCHEMA.n_landmarks, 3) and np.isfinite(X).all() else self.fallback()

    def extract(self, head: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) landmarks of a head mesh in mm, in the frame of the head."""
        out = {}
        for side in SIDES:
            try:
                X = self.predict_crop(crop.extract_ear(head, side))
            except Exception:  # noqa: BLE001 - an ear that cannot be cropped gets the mean shape
                X = self.fallback()
            out[side] = crop.mirror_points(X) if side == "right" else X
        return out["left"], out["right"]
