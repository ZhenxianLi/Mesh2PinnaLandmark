"""Stage A on one cropped ear: fit the dense shape model to the surface and read the landmarks off the fit.

    place the mean model surface on the crop: canonical pose, then rigid ICP
      -> fit shape coefficients and pose to the surface (`ssm.fit_to_mesh`)
      -> landmarks from the corrector, or read off the fitted surface through the template
      -> resample along the contours and snap onto the surface (`template.finalize`)

The crop is in the canonical frame (`crop.extract_ear`). Everything fitted comes from the bundle, which is
trained on training ears only; nothing here reads a label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import contours, correct, nicp, ssm
from .schema import SCHEMA
from .shape import Rigid
from .template import EarTemplate, finalize

CORRECTORS = {"landmark": correct.LandmarkCorrector, "coefficient": correct.CoefficientCorrector}
PARTS = ("template", "ssm", "curvature", "corrector", "pose", "settings")


def save_npz(path, **arrays) -> None:
    """An npz file of stage A; it records the landmark schema it was built for."""
    np.savez_compressed(path, schema=SCHEMA.name, **arrays)


def load_npz(path) -> dict:
    """The arrays of a file written by `save_npz`, after checking its schema."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if str(d.pop("schema", "")) != SCHEMA.name:
        raise ValueError(f"{path} was not built for the landmark schema {SCHEMA.name}")
    return d


def initial_pose(vertices, target: trimesh.Trimesh, canonical: Rigid | None = None,
                 iterations: int = 8) -> Rigid:
    """Pose of a model surface on a crop: the canonical pose, refined by rigid ICP.

    The canonical pose is where an average training ear sits in the frame of the heads. Starting from the
    centroid of the crop instead is fragile: the crop keeps a varying amount of the surrounding head, so its
    centroid moves with the crop rather than with the ear, and a fit started far off can settle on a close
    surface match in the wrong place. The centroid is used only when no canonical pose is given.
    """
    v = np.asarray(vertices, float)
    start = canonical
    if start is None:
        start = Rigid(np.eye(3), np.asarray(target.vertices).mean(axis=0) - v.mean(axis=0))
    return nicp.rigid_icp(v, target, start, iterations)


@dataclass
class ModelBundle:
    """Everything stage A needs at inference."""
    template: EarTemplate
    model: ssm.DenseSSM
    model_curvature: np.ndarray | None = None    # expected curvature feature at every model vertex
    corrector: correct.LandmarkCorrector | correct.CoefficientCorrector | None = None
    canonical_pose: Rigid | None = None           # model frame -> where an average training ear sits
    resampler: contours.Resampler = field(default_factory=contours.Resampler)
    fit: ssm.FitConfig = field(default_factory=ssm.FitConfig)

    def to_arrays(self) -> dict[str, dict]:
        """The bundle as named groups of arrays, one npz file per group."""
        parts = {"template": self.template.to_arrays(), "ssm": self.model.to_arrays(),
                 "settings": {"fit": self.fit.to_json(), **self.resampler.to_arrays()}}
        if self.model_curvature is not None:
            parts["curvature"] = {"curvature": self.model_curvature}
        if self.corrector is not None:
            kind = next(k for k, c in CORRECTORS.items() if isinstance(self.corrector, c))
            parts["corrector"] = {"kind": kind, **self.corrector.to_arrays()}
        if self.canonical_pose is not None:
            p = self.canonical_pose
            parts["pose"] = {"rotation": p.rotation, "translation": p.translation, "scale": p.scale}
        return parts

    @classmethod
    def from_arrays(cls, parts: dict) -> "ModelBundle":
        corrector = pose = None
        if "corrector" in parts:
            d = dict(parts["corrector"])
            corrector = CORRECTORS[str(d.pop("kind"))].from_arrays(d)
        if "pose" in parts:
            d = parts["pose"]
            pose = Rigid(np.asarray(d["rotation"], float), np.asarray(d["translation"], float),
                         float(d["scale"]))
        s = parts["settings"]
        mc = np.asarray(parts["curvature"]["curvature"], float) if "curvature" in parts else None
        model = ssm.DenseSSM.from_arrays(parts["ssm"])
        t = dict(parts["template"])
        if "vertices" not in t:
            # a released bundle carries no copy of the template ear, which is a crop of a published mesh. Only
            # its faces and the embedding of the landmarks enter inference (EarTemplate.transfer, applied to
            # model surfaces), so the mean model surface, of the same topology, stands in for its vertices.
            t["vertices"], t["faces"] = model.mean, model.faces
        return cls(template=EarTemplate.from_arrays(t), model=model, model_curvature=mc, corrector=corrector,
                   canonical_pose=pose, resampler=contours.Resampler.from_arrays(s),
                   fit=ssm.FitConfig.from_json(str(s["fit"])))

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        parts = self.to_arrays()
        for name in PARTS:
            path = directory / f"{name}.npz"
            if name in parts:
                save_npz(path, **parts[name])
            elif path.exists():
                path.unlink()                      # an optional part left over from an earlier bundle

    @classmethod
    def load(cls, directory) -> "ModelBundle":
        directory = Path(directory)
        if not (directory / "ssm.npz").exists():
            raise FileNotFoundError(f"no stage A bundle in {directory}")
        return cls.from_arrays({n: load_npz(directory / f"{n}.npz") for n in PARTS
                                if (directory / f"{n}.npz").exists()})


def fit_ear(bundle: ModelBundle, mesh: trimesh.Trimesh, curvature=None) -> tuple[np.ndarray, Rigid]:
    """Shape coefficients and pose of the model fitted to one crop (canonical frame); `curvature` is the cached
    curvature feature of the crop, computed when not given."""
    start = initial_pose(bundle.model.mean, mesh, bundle.canonical_pose)
    return ssm.fit_to_mesh(bundle.model, mesh, bundle.fit, initial=start,
                           model_curvature=bundle.model_curvature, target_curvature=curvature)


def landmarks_of_fit(bundle: ModelBundle, coeffs, pose: Rigid, corrected: bool = True) -> np.ndarray:
    """Landmarks of a fit in the frame of the crop, before post-processing; `corrected=False` reads them off the
    fitted surface even when the bundle has a corrector."""
    c = bundle.corrector if corrected else None
    if isinstance(c, correct.LandmarkCorrector):
        return pose.apply(c.apply(coeffs))
    if isinstance(c, correct.CoefficientCorrector):
        coeffs = c.apply(coeffs)
    return bundle.template.transfer(pose.apply(bundle.model.decode(coeffs)))


def mean_landmarks(bundle: ModelBundle) -> np.ndarray:
    """Landmarks of the mean model surface at the canonical pose: the answer without any fit."""
    pose = bundle.canonical_pose or Rigid(np.eye(3), np.zeros(3))
    return pose.apply(bundle.template.transfer(bundle.model.mean))


def predict_ear(bundle: ModelBundle, mesh: trimesh.Trimesh, curvature=None,
                resampler: contours.Resampler | None = None, snap: bool = True) -> np.ndarray:
    """Landmarks (n_landmarks, 3) of one crop in the canonical frame, resampled with the bundle's policy unless
    `resampler` is given."""
    coeffs, pose = fit_ear(bundle, mesh, curvature)
    return finalize(landmarks_of_fit(bundle, coeffs, pose), mesh if snap else None,
                    bundle.resampler if resampler is None else resampler)
