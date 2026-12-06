"""Pixel grid of an orthographic view of an ear.

Columns u run along x (back to front), rows v run down along z, and the depth of a pixel is its y coordinate
(larger: closer to a camera that looks from +y towards the head). Pixel i covers [i, i + 1) in continuous
coordinates, so its centre is i + 0.5; heatmap targets, decoding, the depth readout and the image warps of the
augmentation all follow this one convention, which keeps them free of half-pixel offsets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    x0: float     # x of the left edge of column 0, mm
    z1: float     # z of the top edge of row 0, mm
    px: float     # pixel size, mm
    H: int
    W: int

    def to_uv(self, xyz) -> np.ndarray:
        """Continuous pixel coordinates (..., 2) of points (..., 3) given in the frame of the view."""
        xyz = np.asarray(xyz, float)
        return np.stack([(xyz[..., 0] - self.x0) / self.px, (self.z1 - xyz[..., 2]) / self.px], axis=-1)

    def to_xz(self, uv) -> tuple[np.ndarray, np.ndarray]:
        uv = np.asarray(uv, float)
        return self.x0 + uv[..., 0] * self.px, self.z1 - uv[..., 1] * self.px

    def sample(self, image, uv) -> np.ndarray:
        """Bilinear value of an (H, W) image at continuous pixel coordinates (n, 2); clamped at the border."""
        return bilinear(np.asarray(image)[None], np.asarray(uv, float)[None])[0]

    def as_array(self) -> np.ndarray:
        return np.array([self.x0, self.z1, self.px, self.H, self.W], float)

    @classmethod
    def from_array(cls, a) -> "Frame":
        a = np.asarray(a, float).ravel()
        return cls(float(a[0]), float(a[1]), float(a[2]), int(round(a[3])), int(round(a[4])))


def bilinear(maps, uv) -> np.ndarray:
    """Values of maps (K, H, W) at coordinates uv (K, n, 2): map k is read at the n points of uv[k]."""
    maps = np.asarray(maps, np.float64)
    K, H, W = maps.shape
    u = np.clip(np.asarray(uv[..., 0], float) - 0.5, 0.0, W - 1.0)
    v = np.clip(np.asarray(uv[..., 1], float) - 0.5, 0.0, H - 1.0)
    u0 = np.minimum(np.floor(u).astype(np.int64), max(W - 2, 0))
    v0 = np.minimum(np.floor(v).astype(np.int64), max(H - 2, 0))
    u1, v1 = np.minimum(u0 + 1, W - 1), np.minimum(v0 + 1, H - 1)
    fu, fv = u - u0, v - v0
    k = np.arange(K).reshape((K,) + (1,) * (u.ndim - 1))
    return ((1 - fv) * ((1 - fu) * maps[k, v0, u0] + fu * maps[k, v0, u1])
            + fv * ((1 - fu) * maps[k, v1, u0] + fu * maps[k, v1, u1]))
