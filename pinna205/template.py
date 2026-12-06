"""The template ear: one training ear, decimated, with its landmarks embedded in its surface.

A landmark is stored as a point of one face (barycentric coordinates) plus a small offset in the frame of that
face. When the template is deformed onto another ear the landmarks follow the deformation, which keeps them on
the surface and in order. The offset is needed because decimation moves the surface a little and the labels do
not lie exactly on the decimated surface; without it every prediction would carry that fixed offset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from . import contours
from .crop import largest_component
from .schema import SCHEMA
from .shape import generalized_procrustes


def barycentric_embed(mesh: trimesh.Trimesh, points) -> tuple[np.ndarray, np.ndarray]:
    """(face index, barycentric weights) of the closest surface point of every point."""
    closest, _, face_idx = mesh.nearest.on_surface(np.asarray(points, float))
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face_idx], closest)
    return np.asarray(face_idx, np.int64), np.asarray(bary, float)


def barycentric_eval(vertices, faces, face_idx, bary) -> np.ndarray:
    """Embedded points evaluated on a (possibly deformed) vertex set."""
    tri = np.asarray(vertices, float)[np.asarray(faces)[face_idx]]     # (n, 3, 3)
    return np.einsum("nij,ni->nj", tri, bary)


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric decimation to about `target_faces` faces, without degenerate faces or loose pieces.

    Decimation is what makes the registration affordable (one linear system over all template vertices per
    iteration), so a failure is raised rather than replaced by the full mesh.
    """
    if len(mesh.faces) <= target_faces:
        return mesh
    simple = mesh.simplify_quadric_decimation(face_count=target_faces)
    simple.update_faces(simple.nondegenerate_faces())
    simple.remove_unreferenced_vertices()
    if not len(simple.faces):
        raise RuntimeError("decimation produced an empty mesh")
    return largest_component(simple)


def _face_frames(vertices, faces, face_idx) -> np.ndarray:
    """Orthonormal frame of every selected face; columns: first edge, in-plane perpendicular, face normal."""
    tri = np.asarray(vertices, float)[np.asarray(faces)[face_idx]]
    e1 = tri[:, 1] - tri[:, 0]
    normal = np.cross(e1, tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    t1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    return np.stack([t1, np.cross(normal, t1), normal], axis=-1)


@dataclass
class EarTemplate:
    """A template ear mesh with its landmarks embedded in the surface."""
    mesh: trimesh.Trimesh
    face_idx: np.ndarray       # (n_landmarks,)
    bary: np.ndarray           # (n_landmarks, 3)
    landmarks: np.ndarray      # (n_landmarks, 3), the labels of the template ear
    residual: np.ndarray       # (n_landmarks, 3), offset of each label in the frame of its face
    ear: str = ""

    @classmethod
    def from_ear(cls, mesh: trimesh.Trimesh, landmarks, target_faces: int = 4000,
                 ear: str = "") -> "EarTemplate":
        landmarks = np.asarray(landmarks, float)
        if landmarks.shape != (SCHEMA.n_landmarks, 3):
            raise ValueError(f"expected {(SCHEMA.n_landmarks, 3)} landmarks, got {landmarks.shape}")
        simple = decimate(mesh, target_faces)
        face_idx, bary = barycentric_embed(simple, landmarks)
        on_surface = barycentric_eval(simple.vertices, simple.faces, face_idx, bary)
        frames = _face_frames(simple.vertices, simple.faces, face_idx)
        residual = np.einsum("nji,nj->ni", frames, landmarks - on_surface)   # turns with the face
        return cls(mesh=simple, face_idx=face_idx, bary=bary, landmarks=landmarks, residual=residual, ear=ear)

    def transfer(self, vertices) -> np.ndarray:
        """Landmarks read off a deformed copy of the template (vertices in template order)."""
        base = barycentric_eval(vertices, self.mesh.faces, self.face_idx, self.bary)
        frames = _face_frames(vertices, self.mesh.faces, self.face_idx)
        return base + np.einsum("nij,nj->ni", frames, self.residual)

    def verify(self) -> float:
        """Largest error of the embedded landmarks re-evaluated on the template itself (mm)."""
        return float(np.abs(self.transfer(self.mesh.vertices) - self.landmarks).max())

    def to_arrays(self) -> dict:
        return {"vertices": np.asarray(self.mesh.vertices, float),
                "faces": np.asarray(self.mesh.faces, np.int64), "face_idx": self.face_idx, "bary": self.bary,
                "landmarks": self.landmarks, "residual": self.residual, "ear": self.ear}

    @classmethod
    def from_arrays(cls, d) -> "EarTemplate":
        mesh = trimesh.Trimesh(vertices=np.asarray(d["vertices"], float),
                               faces=np.asarray(d["faces"], np.int64), process=False)
        return cls(mesh=mesh, face_idx=np.asarray(d["face_idx"], np.int64), bary=np.asarray(d["bary"], float),
                   landmarks=np.asarray(d["landmarks"], float), residual=np.asarray(d["residual"], float),
                   ear=str(d["ear"]))


def choose_template_index(shapes) -> int:
    """Position of the shape closest to the Procrustes mean of a stack (n, n_landmarks, 3): the template that
    has to extrapolate least towards any other ear."""
    aligned, mean = generalized_procrustes(shapes)
    return int(np.argmin(np.linalg.norm(aligned - mean, axis=-1).mean(axis=-1)))


def finalize(landmarks, mesh: trimesh.Trimesh | None = None,
             resampler: contours.Resampler | None = None) -> np.ndarray:
    """Transferred landmarks resampled along their contours by `resampler` and snapped onto `mesh`."""
    return contours.refine(landmarks, mesh, resampler)
