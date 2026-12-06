"""Cropping one ear out of a head mesh and mirroring it into the canonical frame.

The crop box (`assets/roi.json`) is fixed in the canonical frame and does not depend on the labels. Right ears
are mirrored across the midsagittal plane, so downstream code sees every ear as a left ear; the reflection
reverses the face winding, which is flipped back to keep the normals pointing outwards.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

from .schema import SCHEMA

ROI_FILE = Path(__file__).resolve().parent / "assets" / "roi.json"


@lru_cache(maxsize=1)
def roi() -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) corners of the crop box in the canonical frame, mm."""
    doc = json.loads(ROI_FILE.read_text())
    if doc["schema"] != SCHEMA.name:
        raise ValueError(f"{ROI_FILE} is for schema {doc['schema']}, not {SCHEMA.name}")
    return np.array(doc["lower_mm"], float), np.array(doc["upper_mm"], float)


def roi_bounds(side: str) -> tuple[np.ndarray, np.ndarray]:
    """Crop box of one ear in the head frame."""
    lower, upper = roi()
    if side == "left":
        return lower.copy(), upper.copy()
    if side != "right":
        raise ValueError(f"side must be left or right, not {side!r}")
    D = np.diag(SCHEMA.mirror())
    a, b = lower * D, upper * D
    return np.minimum(a, b), np.maximum(a, b)


def mirror_points(points) -> np.ndarray:
    """Reflection across the midsagittal plane; its own inverse."""
    return np.asarray(points, float) @ SCHEMA.mirror()


def mirror_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=mirror_points(mesh.vertices), faces=np.asarray(mesh.faces)[:, ::-1],
                           process=False)


def largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """The connected component with the most vertices (drops debris cut loose by the box)."""
    parts = mesh.split(only_watertight=False)
    return mesh if len(parts) <= 1 else max(parts, key=lambda m: len(m.vertices))


def crop_box(mesh: trimesh.Trimesh, lower, upper) -> trimesh.Trimesh:
    """Faces whose three vertices lie inside the box, with compact vertex indices; adds no geometry."""
    v = np.asarray(mesh.vertices)
    inside = np.all((v >= lower) & (v <= upper), axis=1)
    faces = np.asarray(mesh.faces)[inside[mesh.faces].all(axis=1)]
    if not len(faces):
        raise ValueError("the crop box holds no face")
    used = np.unique(faces)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return trimesh.Trimesh(vertices=v[used], faces=remap[faces], process=False)


@dataclass(frozen=True)
class EarCrop:
    """One ear, cropped and in the canonical frame; `landmarks` too when given."""
    ear: str
    side: str
    mesh: trimesh.Trimesh
    landmarks: np.ndarray | None = None

    def to_head_frame(self, points) -> np.ndarray:
        """Canonical-frame points mapped back into the frame of the head."""
        return mirror_points(points) if self.side == "right" else np.asarray(points, float)


def extract_ear(head: trimesh.Trimesh, side: str, landmarks=None, ear: str = "",
                keep_largest: bool = True) -> EarCrop:
    """Crop one ear of a head mesh (mm) and bring it, and its landmarks, into the canonical frame."""
    lower, upper = roi_bounds(side)
    mesh = crop_box(head, lower, upper)
    if keep_largest:
        mesh = largest_component(mesh)
    lm = None if landmarks is None else np.asarray(landmarks, float)
    if side == "right":
        mesh = mirror_mesh(mesh)
        lm = None if lm is None else mirror_points(lm)
    return EarCrop(ear=ear, side=side, mesh=mesh, landmarks=lm)


def inside_roi(points) -> bool:
    """True if every canonical-frame point lies in the crop box."""
    lower, upper = roi()
    P = np.asarray(points, float)
    return bool(np.all((P >= lower) & (P <= upper)))
