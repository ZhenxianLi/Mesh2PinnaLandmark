"""Landmark layout of the HUTUBS pinna benchmark.

The 205 landmarks of Fantini et al. (2024) lie on four open contours of the pinna, annotated on lateral depth
images: the outer helix edge (49 points), the concha outline (68), the fossa triangularis (18) and the inner
helix edge (70). Only the two ends of a contour are set by anatomy. The points between them are not evenly
spaced: their relative spacing follows a profile shared across ears, the trace of the template the annotators
moved onto each image. Index ranges here are 0-based and half-open; the published MATLAB indices are 1-based
and inclusive (1-49, 50-117, 118-135, 136-205). Other modules read the layout and the named points from here
and hold no indices of their own.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Contour:
    name: str
    start: int                       # first index, 0-based
    stop: int                        # one past the last index
    closed: bool = False
    anchors: tuple[int, ...] = ()    # points set by anatomy; default: the two ends
    role: str = "reflector"          # acoustic role, read only by the acoustic scripts

    def __post_init__(self) -> None:
        if self.stop - self.start < 2:
            raise ValueError(f"contour {self.name} needs at least two points")
        if not self.anchors:
            object.__setattr__(self, "anchors", (self.start, self.stop - 1))
        a = tuple(int(i) for i in self.anchors)
        object.__setattr__(self, "anchors", a)
        if list(a) != sorted(set(a)) or a[0] < self.start or a[-1] >= self.stop:
            raise ValueError(f"anchors of {self.name} must be increasing and inside the contour")
        if not self.closed and (a[0] != self.start or a[-1] != self.stop - 1):
            raise ValueError(f"the open contour {self.name} must be anchored at both ends")

    @property
    def size(self) -> int:
        return self.stop - self.start

    @property
    def indices(self) -> np.ndarray:
        return np.arange(self.start, self.stop)

    def segments(self) -> list[tuple[int, int]]:
        """Consecutive anchor pairs; a closed contour also gets the segment that wraps around."""
        a = list(self.anchors)
        segs = list(zip(a[:-1], a[1:]))
        if self.closed:
            segs.append((a[-1], a[0]))
        return segs


@dataclass(frozen=True)
class Schema:
    name: str
    contours: tuple[Contour, ...]
    mirror_axis: int = 1
    frame: str = "mm; x towards the nose, y towards the left ear, z up; origin between the ear canals"
    blocks: tuple[tuple[int, int], ...] = ()   # landmark blocks for distance pooling; default: the contours
    named: tuple[tuple[str, int], ...] = ()    # single landmarks referred to by name

    def __post_init__(self) -> None:
        pos = 0
        for c in self.contours:
            if c.start != pos:
                raise ValueError(f"contour {c.name} starts at {c.start}, expected {pos}")
            pos = c.stop
        if not self.blocks:
            object.__setattr__(self, "blocks", tuple((c.start, c.stop) for c in self.contours))
        covered = sorted(i for a, b in self.blocks for i in range(a, b))
        if covered != list(range(pos)):
            raise ValueError("the blocks must cover every landmark exactly once")
        if any(not 0 <= i < pos for _, i in self.named) or len({n for n, _ in self.named}) != len(self.named):
            raise ValueError("named points must be distinct names of existing landmarks")

    @property
    def n_landmarks(self) -> int:
        return self.contours[-1].stop

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.contours)

    def contour(self, name: str) -> Contour:
        for c in self.contours:
            if c.name == name:
                return c
        raise KeyError(name)

    def point(self, name: str) -> int:
        """Index of a named landmark."""
        for n, i in self.named:
            if n == name:
                return i
        raise KeyError(name)

    def ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((c.start, c.stop) for c in self.contours)

    @property
    def anchors(self) -> np.ndarray:
        return np.array(sorted(i for c in self.contours for i in c.anchors))

    def contour_ids(self) -> np.ndarray:
        """Index of the contour of every landmark."""
        ids = np.empty(self.n_landmarks, int)
        for k, c in enumerate(self.contours):
            ids[c.start:c.stop] = k
        return ids

    def mirror(self) -> np.ndarray:
        """Reflection that maps a right ear into the frame of a left ear."""
        D = np.eye(3)
        D[self.mirror_axis, self.mirror_axis] = -1.0
        return D

    def tangents(self, X) -> np.ndarray:
        """Unit tangent of every landmark: central differences inside a contour, one-sided at open ends."""
        X = np.asarray(X, float)
        T = np.empty_like(X)
        for c in self.contours:
            seg = X[..., c.start:c.stop, :]
            if c.closed:
                d = np.roll(seg, -1, axis=-2) - np.roll(seg, 1, axis=-2)
            else:
                d = np.empty_like(seg)
                d[..., 1:-1, :] = seg[..., 2:, :] - seg[..., :-2, :]
                d[..., 0, :] = seg[..., 1, :] - seg[..., 0, :]
                d[..., -1, :] = seg[..., -1, :] - seg[..., -2, :]
            T[..., c.start:c.stop, :] = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        return T

    def to_dict(self) -> dict:
        return {"name": self.name, "mirror_axis": self.mirror_axis, "frame": self.frame,
                "blocks": [list(b) for b in self.blocks], "named": {n: i for n, i in self.named},
                "contours": [{"name": c.name, "start": c.start, "stop": c.stop, "closed": c.closed,
                              "anchors": list(c.anchors), "role": c.role} for c in self.contours]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        return cls(name=d["name"], mirror_axis=d["mirror_axis"], frame=d["frame"],
                   blocks=tuple(tuple(b) for b in d["blocks"]),
                   named=tuple((n, int(i)) for n, i in d.get("named", {}).items()),
                   contours=tuple(Contour(c["name"], c["start"], c["stop"], c["closed"], tuple(c["anchors"]),
                                          c["role"]) for c in d["contours"]))


HUTUBS205 = Schema(
    name="fantini2024-205",
    contours=(Contour("outer_helix", 0, 49),
              Contour("concha", 49, 117, role="resonator"),
              Contour("fossa_triangularis", 117, 135, role="cavity"),
              Contour("inner_helix", 135, 205)),
    named=(("tragus", 68),),   # point 69 of the published 1-based numbering
)
SCHEMA = HUTUBS205
