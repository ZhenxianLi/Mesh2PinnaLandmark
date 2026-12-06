"""Collected boundary-element results (scripts/acoustic/collect.py), the HUTUBS HRTFs on the same directions, and
the comparison of two sets of spectra used throughout the study.

A comparison gives the spectral distance per direction (pinna205.acoustic.spectra.spectral_distance), its
median and 90th percentile over the directions, and the N1 shift: the median over the frontal median-plane
directions with a notch in both spectra of the relative shift of N1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import RUNS_DIR
from . import sofa, spectra
from .grid import EvalGrid

RESULTS = RUNS_DIR / "acoustic" / "bem_results.npz"


@dataclass
class Results:
    freqs: np.ndarray
    grid: EvalGrid
    levels: dict            # run tag <ear>__<variant> -> level in dB (directions, frequencies)

    def tag(self, ear: str, variant: str) -> str:
        return f"{ear}__{variant}"

    def has(self, ear: str, variant: str) -> bool:
        return self.tag(ear, variant) in self.levels

    def level(self, ear: str, variant: str) -> np.ndarray:
        return self.levels[self.tag(ear, variant)]


def load(path=RESULTS) -> Results:
    z = np.load(Path(path))
    g = EvalGrid(z["azimuth_deg"], z["elevation_deg"], float(z["radius_m"]), z["measured_index"],
                 z["simulated_index"])
    return Results(z["frequencies_hz"], g, {str(t): z[f"level__{t}"] for t in z["runs"]})


def hutubs_level(subject: str, side: str, kind: str, freqs, grid: EvalGrid, root=sofa.HRIR_DIR):
    """(positions in `grid`, level in dB (positions, frequencies)) of the HUTUBS HRTFs of one ear on the
    directions of `grid` that belong to the measured or simulated grid."""
    h = sofa.load_hrirs(subject, kind, root)
    pos, idx = grid.subset(kind)
    return pos, spectra.ir_level(h.ear(side)[idx], h.fs, freqs)


def compare(test, ref, freqs, grid: EvalGrid, positions=None) -> dict:
    """Spectral distance and N1 shift of `test` against `ref`, both (directions, frequencies) on the grid
    directions `positions` (default all)."""
    pos = np.arange(len(grid)) if positions is None else np.asarray(positions)
    sd = spectra.spectral_distance(test, ref)
    where = {p: i for i, p in enumerate(pos)}
    mp = [where[p] for p in grid.median_plane() if p in where]
    shift, n = spectra.notch_shift(spectra.notches(freqs, np.asarray(ref)[mp]),
                                   spectra.notches(freqs, np.asarray(test)[mp])) if mp else (float("nan"), 0)
    return {"sd_median_db": float(np.median(sd)), "sd_p90_db": float(np.percentile(sd, 90)),
            "directions": int(len(sd)), "n1_shift": shift, "n1_directions": n, "median_plane_directions": len(mp)}
