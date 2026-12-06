"""The one cache of the benchmark: every included ear cropped, in the canonical frame, one npz per ear.

`scripts/stage_a/build_cache.py` writes it; reading an npz is far cheaper than loading and cropping a head.
Labels read from the cache are reported to the fold guard, like those read by `io.load_label`.
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh

from . import crop, folds, io
from .config import CACHE_DIR
from .schema import SCHEMA

EAR_CACHE = CACHE_DIR / "ears"


def cache_path(ear: str, cache_dir=EAR_CACHE) -> Path:
    return Path(cache_dir) / f"{ear}.npz"


def write_ear(ear: str, head: trimesh.Trimesh | None = None, cache_dir=EAR_CACHE) -> int:
    """Crop one ear from its head (loaded when not given) into the cache; returns its number of vertices."""
    subject, side = io.split_ear(ear)
    head = io.load_head(subject) if head is None else head
    c = crop.extract_ear(head, side, landmarks=io.load_label(ear), ear=ear)
    if not crop.inside_roi(c.landmarks):
        raise ValueError(f"{ear}: a label lies outside the crop box")
    path = cache_path(ear, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vertices=c.mesh.vertices.astype(np.float32), faces=c.mesh.faces.astype(np.int32),
                        landmarks=c.landmarks, ear=ear, side=side, schema=SCHEMA.name)
    return len(c.mesh.vertices)


class CachedEar:
    """One cached ear in the canonical frame."""

    def __init__(self, ear: str, path: Path) -> None:
        self.ear = ear
        self.subject, self.side = io.split_ear(ear)
        self.path = path

    @cached_property
    def _data(self) -> dict:
        z = np.load(self.path)
        if str(z["schema"]) != SCHEMA.name:
            raise ValueError(f"{self.path}: schema {z['schema']}, expected {SCHEMA.name}")
        return {k: z[k] for k in ("vertices", "faces", "landmarks")}

    @property
    def vertices(self) -> np.ndarray:
        return self._data["vertices"].astype(np.float64)

    @property
    def faces(self) -> np.ndarray:
        return self._data["faces"].astype(np.int64)

    @cached_property
    def _landmarks(self) -> np.ndarray:
        """The labels alone: one member of the archive is read and the mesh stays compressed."""
        with np.load(self.path) as z:
            if str(z["schema"]) != SCHEMA.name:
                raise ValueError(f"{self.path}: schema {z['schema']}, expected {SCHEMA.name}")
            return z["landmarks"].astype(np.float64)

    @property
    def landmarks(self) -> np.ndarray:
        folds.label_access(self.ear)
        return self._landmarks.copy()

    @cached_property
    def mesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)

    @cached_property
    def curvature(self) -> np.ndarray:
        """Curvature feature of the ear, computed once (several folds fit the same ear)."""
        from .curvature import curvature_feature
        return curvature_feature(self.mesh)

    def crop(self, with_landmarks: bool = False) -> crop.EarCrop:
        return crop.EarCrop(self.ear, self.side, self.mesh, self.landmarks if with_landmarks else None)


class EarSet:
    """The included ears of the benchmark (`folds.ears()`), in the order of that list."""

    def __init__(self, cache_dir=EAR_CACHE, ears: list[str] | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        names = folds.ears() if ears is None else list(ears)
        missing = [e for e in names if not cache_path(e, self.cache_dir).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} ears missing from {self.cache_dir} (first {missing[0]}); "
                                    "run scripts/stage_a/build_cache.py")
        self.ears = [CachedEar(e, cache_path(e, self.cache_dir)) for e in names]
        self.names = names

    def __len__(self) -> int:
        return len(self.ears)

    def __getitem__(self, i: int) -> CachedEar:
        return self.ears[i]

    def __iter__(self):
        return iter(self.ears)

    def index(self, ear: str) -> int:
        return self.names.index(ear)

    def indices(self, ears) -> np.ndarray:
        pos = {e: i for i, e in enumerate(self.names)}
        return np.array([pos[e] for e in ears], np.int64)

    def fold_indices(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """(training, test) positions of a fold, restricted to the ears of this set."""
        f = np.array([folds.fold_of_ear(e) for e in self.names])
        return np.flatnonzero(f != fold), np.flatnonzero(f == fold)

    def landmarks(self, idx=None) -> np.ndarray:
        """Labels (n, n_landmarks, 3) of the ears at positions `idx` (all ears by default)."""
        idx = range(len(self)) if idx is None else idx
        return np.stack([self.ears[i].landmarks for i in idx])

    def subjects(self) -> list[str]:
        return [e.subject for e in self.ears]
