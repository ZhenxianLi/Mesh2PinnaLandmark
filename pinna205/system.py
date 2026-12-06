"""The delivered estimator: stage A, the image line, the repair of the prior, the surface line and the fusion.

    LandmarkExtractor().extract(head) -> (left, right), each (n_landmarks, 3), mm, in the frame of the head

Each ear is cropped and mirrored into the canonical frame. Stage A fits the shape model and gives the prior; the
image line predicts from rendered views; where the two disagree by more than the repair threshold, the prior is
replaced by the image-line estimate; the surface line refines the prior on the mesh; the two lines are fused
with the per-landmark weights along and across the contour, and the result is resampled by the policy chosen
in cross-validation and snapped onto the surface. The lines enter the fusion snapped but not resampled, as in
the cross-validation (scripts/assembly/eval_assembly.py), so inference runs what was measured.

Bundles, all checked to be of SCHEMA, in MODEL_DIR: stage_a/, image/, surface/ and assembly.npz. An ear that
fails at a step keeps the estimate of the step before (the surface line alone, the image line alone, the prior,
the mean shape of stage A at worst), so the extractor always returns finite arrays of the right shape; the
steps taken are reported by `predict_ear`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from . import contours, crop
from .config import MODEL_DIR, SIDES
from .fusion import FusionTable
from .schema import SCHEMA


def _finite(X) -> bool:
    X = np.asarray(X)
    return X.shape == (SCHEMA.n_landmarks, 3) and bool(np.isfinite(X).all())


class Assembly:
    """Fusion table, final resampling and repair threshold of the delivered estimator (assembly.npz)."""

    def __init__(self, path) -> None:
        with np.load(path) as d:
            self.table = FusionTable.from_arrays(d)
            self.resampler = contours.Resampler.from_arrays(d)
            self.repair_tau = float(d["repair_tau"])
            self.repair_unit = str(d["repair_unit"])

    def repair(self, prior, image) -> tuple[np.ndarray, int]:
        """The prior with the image-line estimate where they disagree by more than tau, and how many ears
        (0 or 1) or landmarks were replaced."""
        d = np.linalg.norm(np.asarray(prior, float) - np.asarray(image, float), axis=-1)
        if self.repair_unit == "ear":
            return (np.asarray(image, float).copy(), 1) if d.mean() > self.repair_tau else (prior, 0)
        bad = d > self.repair_tau
        out = np.asarray(prior, float).copy()
        out[bad] = np.asarray(image, float)[bad]
        return out, int(bad.sum())


class LandmarkExtractor:
    """The full estimator; the components are loaded on first use and can be passed in (tests, ablations)."""

    def __init__(self, model_dir=MODEL_DIR, device: str = "cpu", stage_a=None, image_line=None, surface=None,
                 assembly: Assembly | None = None) -> None:
        self.dir = Path(model_dir)
        self.device = device
        self._stage_a, self._image, self._surface, self._assembly = stage_a, image_line, surface, assembly

    @property
    def stage_a(self):
        if self._stage_a is None:
            from .stage_a import StageA
            self._stage_a = StageA(self.dir / "stage_a")
        return self._stage_a

    @property
    def image_line(self):
        if self._image is None:
            from .image.image_line import ImageLine
            self._image = ImageLine(self.dir / "image", device=self.device)
        return self._image

    @property
    def surface(self):
        if self._surface is None:
            from .deep.ensemble import SurfaceEnsemble
            self._surface = SurfaceEnsemble(self.dir / "surface", device=self.device)
        return self._surface

    @property
    def assembly(self) -> Assembly:
        if self._assembly is None:
            self._assembly = Assembly(self.dir / "assembly.npz")
        return self._assembly

    def predict_ear(self, ear: crop.EarCrop) -> tuple[np.ndarray, dict]:
        """Landmarks of one cropped ear in the canonical frame, and a report of the steps taken."""
        report = {}
        prior = self.stage_a.predict_crop(ear)
        snap_only = contours.Resampler()
        try:
            image = contours.refine(self.image_line.predict(ear), ear.mesh, snap_only)
            report["image"] = _finite(image)
        except Exception as exc:  # noqa: BLE001 - the estimator degrades to the remaining lines
            image, report["image"] = None, f"failed: {type(exc).__name__}: {exc}"
        if report["image"] is True:
            prior, report["repaired"] = self.assembly.repair(prior, image)
        try:
            surface = self.surface.predict(ear.mesh, prior, snap_only)
            report["surface"] = _finite(surface)
        except Exception as exc:  # noqa: BLE001
            surface, report["surface"] = None, f"failed: {type(exc).__name__}: {exc}"
        a = self.assembly
        if report["image"] is True and report["surface"] is True:
            X, report["used"] = a.table.apply(surface, image), "fusion"
        elif report["surface"] is True:
            X, report["used"] = surface, "surface line"
        elif report["image"] is True:
            X, report["used"] = image, "image line"
        else:
            return prior, {**report, "used": "stage A"}
        X = contours.refine(X, ear.mesh, a.resampler)
        return (X, report) if _finite(X) else (prior, {**report, "used": "stage A"})

    def extract(self, head: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) landmarks of a head mesh in mm, in the frame of the head."""
        out = {}
        for side in SIDES:
            try:
                X, _ = self.predict_ear(crop.extract_ear(head, side))
            except Exception:  # noqa: BLE001 - an ear that cannot be cropped gets the mean shape of stage A
                X = self.stage_a.fallback()
            out[side] = crop.mirror_points(X) if side == "right" else X
        return out["left"], out["right"]
