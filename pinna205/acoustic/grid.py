"""Directions at which the boundary-element results are evaluated.

The grid is the union of the measured and the simulated HUTUBS grids inside the frontal sector (|azimuth| <= 30
deg, elevation from -45 to 90 deg), at the radius of the SOFA files. Each direction keeps the exact angles of the
file it comes from and its index in the measured and in the simulated grid (-1 where it is absent), so that a
result is matched to either set of HRTFs by index, never by a nearest neighbour. On HUTUBS the sector holds 72
measured and 255 simulated directions, two of them in both grids, (0, 0) and (0, 90): 325 directions, 31 of them
in the frontal median plane (azimuth 0).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import sofa

MAX_AZIMUTH = 30.0
ELEVATION = (-45.0, 90.0)
DECIMALS = 6        # angles that agree to 1e-6 deg are one direction


def wrap(azimuth) -> np.ndarray:
    """Azimuth in (-180, 180] deg."""
    a = (np.asarray(azimuth, float) + 180.0) % 360.0 - 180.0
    return np.where(a == -180.0, 180.0, a)


def keys(azimuth, elevation) -> list[tuple[float, float]]:
    """Exact keys of directions: wrapped azimuth and elevation rounded to DECIMALS; azimuth 0 at the poles."""
    a, e = wrap(azimuth), np.asarray(elevation, float)
    a = np.where(np.abs(e) >= 90.0 - 10.0 ** -DECIMALS, 0.0, a)
    return [(round(float(x), DECIMALS) + 0.0, round(float(y), DECIMALS) + 0.0) for x, y in zip(a, e)]


def in_sector(azimuth, elevation, max_azimuth: float = MAX_AZIMUTH, elevation_range=ELEVATION) -> np.ndarray:
    eps = 10.0 ** -DECIMALS
    a, e = wrap(azimuth), np.asarray(elevation, float)
    a = np.where(np.abs(e) >= 90.0 - eps, 0.0, a)
    return (np.abs(a) <= max_azimuth + eps) & (e >= elevation_range[0] - eps) & (e <= elevation_range[1] + eps)


@dataclass(frozen=True)
class EvalGrid:
    azimuth: np.ndarray          # deg, wrapped to (-180, 180]
    elevation: np.ndarray        # deg
    radius: float                # m
    measured: np.ndarray         # index in the measured grid, -1 if absent
    simulated: np.ndarray        # index in the simulated grid, -1 if absent

    def __len__(self) -> int:
        return len(self.azimuth)

    def points(self) -> np.ndarray:
        """Cartesian positions in m (x to the nose, y to the left ear, z up)."""
        return sofa.cartesian(self.azimuth, self.elevation, np.full(len(self), self.radius))

    def keys(self) -> list[tuple[float, float]]:
        return keys(self.azimuth, self.elevation)

    def median_plane(self) -> np.ndarray:
        """Positions of the frontal median-plane directions (azimuth 0), sorted by elevation."""
        idx = np.flatnonzero(np.array([k[0] == 0.0 for k in self.keys()]))
        return idx[np.argsort(self.elevation[idx], kind="stable")]

    def subset(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """(positions in this grid, indices in the HUTUBS grid) of the directions of one HUTUBS grid."""
        idx = self.measured if kind == "measured" else self.simulated
        pos = np.flatnonzero(idx >= 0)
        return pos, idx[pos]

    def to_dict(self) -> dict:
        return {"radius_m": self.radius, "max_azimuth_deg": MAX_AZIMUTH, "elevation_range_deg": list(ELEVATION),
                "azimuth_deg": self.azimuth.tolist(), "elevation_deg": self.elevation.tolist(),
                "measured_index": self.measured.tolist(), "simulated_index": self.simulated.tolist()}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path) -> "EvalGrid":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["azimuth_deg"], float), np.array(d["elevation_deg"], float), float(d["radius_m"]),
                   np.array(d["measured_index"], int), np.array(d["simulated_index"], int))


def union(measured: tuple, simulated: tuple, max_azimuth: float = MAX_AZIMUTH,
          elevation_range=ELEVATION) -> EvalGrid:
    """Grid from two sets of (azimuth, elevation, radius) arrays: the measured directions of the sector in file
    order, then the simulated ones not already present; a direction listed twice in one grid keeps its first
    index."""
    radii = np.concatenate([np.asarray(measured[2], float), np.asarray(simulated[2], float)])
    if np.ptp(radii) > 1e-6:
        raise ValueError(f"the two grids have different radii: {np.unique(radii.round(6))}")
    az, el, mi, si, pos = [], [], [], [], {}
    for which, (a, e, _) in (("measured", measured), ("simulated", simulated)):
        a, e = wrap(a), np.asarray(e, float)
        inside = in_sector(a, e, max_azimuth, elevation_range)
        for i, k in zip(np.flatnonzero(inside), keys(a[inside], e[inside])):
            if k not in pos:
                pos[k] = len(az)
                az.append(0.0 if k[0] == 0.0 else float(a[i]))
                el.append(float(e[i]))
                mi.append(-1)
                si.append(-1)
            own = mi if which == "measured" else si
            if own[pos[k]] < 0:
                own[pos[k]] = int(i)
    return EvalGrid(np.array(az, float), np.array(el, float), float(radii.mean()), np.array(mi, int),
                    np.array(si, int))


def hutubs_grid(subject: str = "pp02", root=sofa.HRIR_DIR) -> EvalGrid:
    """The grid of the study; all HUTUBS subjects share the same two grids (checked by fetch_hrirs.py)."""
    m, s = sofa.load_hrirs(subject, "measured", root), sofa.load_hrirs(subject, "simulated", root)
    return union((m.azimuth, m.elevation, m.radius), (s.azimuth, s.elevation, s.radius))
