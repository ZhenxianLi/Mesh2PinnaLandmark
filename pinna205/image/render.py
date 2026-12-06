"""Orthographic renders of an ear crop from several directions, and the view caches the image line trains on.

A view turns the ear about the centre of the crop box, first by theta degrees about the vertical axis z, then
by phi degrees about the front-back axis x, and looks at it from +y (frame.py has the pixel convention). Every
pixel holds the depth of the outermost surface, its unit normal turned towards the camera, and a mask of the
pixels that received a surface sample; an empty pixel takes the values of the nearest covered one, so the
networks see no artificial step at the silhouette. The frame of a view holds the whole crop box seen from that
direction: it follows from the box alone, never from the labels.

A view cache holds the renders of a set of ears under one view and one pose: `crop` renders the ears as they
lie in the canonical frame, a canonical pose first moves every ear by its own similarity transform onto a
reference shape (scripts/image/canonical_pose.py). Labels are not stored; the targets are made from the labels
of the training ears when a model is trained, under the fold guard.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..config import CACHE_DIR
from ..crop import roi
from ..schema import SCHEMA
from ..shape import Rigid
from .frame import Frame

VIEW_DIR = CACHE_DIR / "views"


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class View:
    theta: float      # turn about the vertical axis z, degrees
    phi: float        # then about the front-back axis x, degrees

    def R(self) -> np.ndarray:
        return rot_x(self.phi) @ rot_z(self.theta)

    @property
    def tag(self) -> str:
        return f"t{self.theta:g}_p{self.phi:g}".replace("-", "m")


def parse_views(spec: str) -> list[View]:
    """'0,20;25,20' -> [View(0, 20), View(25, 20)]."""
    out = []
    for item in spec.split(";"):
        t, p = item.split(",")
        out.append(View(float(t), float(p)))
    return out


def to_view(points, R, centre) -> np.ndarray:
    """Points of the canonical frame in the frame of a view (rotated about `centre`)."""
    return (np.asarray(points, float) - centre) @ np.asarray(R).T + centre


def from_view(points, R, centre) -> np.ndarray:
    return (np.asarray(points, float) - centre) @ np.asarray(R) + centre


def view_frame(view: View, px: float, box=None) -> tuple[Frame, np.ndarray]:
    """(frame, centre of rotation) of a view: the rectangle that holds the crop box seen from that view."""
    lower, upper = roi() if box is None else (np.asarray(box[0], float), np.asarray(box[1], float))
    c = 0.5 * (lower + upper)
    corners = np.array([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
                        for z in (lower[2], upper[2])])
    r = to_view(corners, view.R(), c)
    lo, hi = r.min(axis=0), r.max(axis=0)
    W = int(np.ceil((hi[0] - lo[0]) / px - 1e-9))
    H = int(np.ceil((hi[2] - lo[2]) / px - 1e-9))
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    return Frame(x0=float(cx - 0.5 * W * px), z1=float(cz + 0.5 * H * px), px=float(px), H=H, W=W), c


def render(mesh: trimesh.Trimesh, frame: Frame, R, centre, samples_per_px: float = 12.0,
           seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-buffer render of surface samples: depth (H, W) mm, normal (H, W, 3), mask (H, W).

    The number of samples is `samples_per_px` per pixel of surface area, so it does not depend on the size of
    the frame; a surface facing the camera then leaves a pixel empty with a probability of exp(-samples_per_px).
    """
    n = max(int(np.ceil(samples_per_px * mesh.area / frame.px ** 2)), 1)
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    pts = to_view(pts, R, centre)
    nrm = np.asarray(mesh.face_normals, float)[fidx] @ np.asarray(R).T
    nrm *= np.where(nrm[:, 1:2] < 0, -1.0, 1.0)
    uv = frame.to_uv(pts)
    u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    ok = (u >= 0) & (u < frame.W) & (v >= 0) & (v < frame.H)
    if not ok.any():
        raise ValueError("no surface sample falls inside the frame")
    pix, y, nrm = v[ok] * frame.W + u[ok], pts[ok, 1], nrm[ok]
    order = np.lexsort((-y, pix))                       # by pixel, the outermost sample first
    covered, first = np.unique(pix[order], return_index=True)
    win = order[first]
    depth = np.empty(frame.H * frame.W)
    normal = np.empty((frame.H * frame.W, 3))
    mask = np.zeros(frame.H * frame.W, bool)
    depth[covered], normal[covered], mask[covered] = y[win], nrm[win], True
    if not mask.all():
        hole = np.flatnonzero(~mask)
        grid = np.stack(np.divmod(covered, frame.W), axis=1)
        _, nearest = cKDTree(grid).query(np.stack(np.divmod(hole, frame.W), axis=1))
        depth[hole], normal[hole] = depth[covered[nearest]], normal[covered[nearest]]
    return (depth.reshape(frame.H, frame.W).astype(np.float32),
            normal.reshape(frame.H, frame.W, 3).astype(np.float32), mask.reshape(frame.H, frame.W))


def lift(uv, depth, frame: Frame, R, centre, offset=None) -> np.ndarray:
    """Image coordinates of a view back to 3D: the rendered depth there, plus a predicted offset (mm)."""
    x, z = frame.to_xz(uv)
    y = frame.sample(depth, uv)
    if offset is not None:
        y = y + np.asarray(offset, float)
    return from_view(np.stack([x, y, z], axis=-1), R, centre)


def project(points, frame: Frame, R, centre) -> tuple[np.ndarray, np.ndarray]:
    """(image coordinates (n, 2), depth (n,)) of canonical-frame points in a view."""
    q = to_view(points, R, centre)
    return frame.to_uv(q), q[:, 1]


def posed(mesh: trimesh.Trimesh, transform: Rigid | None) -> trimesh.Trimesh:
    if transform is None:
        return mesh
    return trimesh.Trimesh(vertices=transform.apply(mesh.vertices), faces=np.asarray(mesh.faces), process=False)


# ---------------------------------------------------------------------- view caches

def pose_set(pose: str, fold: int = -1) -> str:
    """Name of a set of renders: `crop`, or the canonical pose of held-out fold k (`canonical_f<k>`), or that of
    the model trained on all ears (`canonical_final`, fold -1)."""
    if pose == "crop":
        return "crop"
    if pose != "canonical":
        raise ValueError(f"pose must be crop or canonical, not {pose!r}")
    return "canonical_final" if fold < 0 else f"canonical_f{fold}"


def cache_path(pose_set_name: str, view: View, views_dir=None) -> Path:
    return Path(VIEW_DIR if views_dir is None else views_dir) / pose_set_name / f"{view.tag}.npz"


@dataclass
class ViewCache:
    """Renders of a set of ears under one view and one pose."""
    names: list[str]
    depth: np.ndarray            # (N, H, W) float32, mm
    normal: np.ndarray           # (N, H, W, 3) float16
    mask: np.ndarray             # (N, H, W) bool
    frame: Frame
    view: View
    centre: np.ndarray
    pose: str
    scale: np.ndarray            # (N,) similarity applied before rendering (identity for the crop pose)
    rotation: np.ndarray         # (N, 3, 3)
    translation: np.ndarray      # (N, 3)
    reference: np.ndarray        # (n_landmarks, 3) shape the poses align to; empty for the crop pose
    samples_per_px: float

    def index(self, ear: str) -> int:
        return self.names.index(ear)

    def transform(self, i: int) -> Rigid:
        return Rigid(self.rotation[i], self.translation[i], float(self.scale[i]))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, names=np.asarray(self.names), depth=self.depth.astype(np.float32),
                            normal=self.normal.astype(np.float16), mask=self.mask, frame=self.frame.as_array(),
                            view=np.array([self.view.theta, self.view.phi]), centre=self.centre, pose=self.pose,
                            scale=self.scale, rotation=self.rotation, translation=self.translation,
                            reference=self.reference, samples_per_px=self.samples_per_px, schema=SCHEMA.name)

    @classmethod
    def load(cls, path) -> "ViewCache":
        z = np.load(path, allow_pickle=False)
        if str(z["schema"]) != SCHEMA.name:
            raise ValueError(f"{path}: schema {z['schema']}, expected {SCHEMA.name}")
        return cls(names=[str(n) for n in z["names"]], depth=z["depth"], normal=z["normal"], mask=z["mask"],
                   frame=Frame.from_array(z["frame"]), view=View(*(float(a) for a in z["view"])),
                   centre=z["centre"].astype(float), pose=str(z["pose"]), scale=z["scale"].astype(float),
                   rotation=z["rotation"].astype(float), translation=z["translation"].astype(float),
                   reference=z["reference"].astype(float), samples_per_px=float(z["samples_per_px"]))
