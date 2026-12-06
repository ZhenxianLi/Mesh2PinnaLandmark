"""HRIRs of the HUTUBS database, read from its SOFA files with h5py.

Every HUTUBS subject has two SimpleFreeFieldHRIR files (AES69, HDF5 underneath): HRIRs measured on one grid of
source directions and HRIRs simulated with a boundary-element method on a denser grid (Brinkmann et al. 2019).
`scripts/acoustic/fetch_hrirs.py` unpacks them as raw/hutubs/hrirs/<subject>_<kind>.sofa. The reader takes the
sampling rate from Data.SamplingRate, converts the source positions to azimuth (counter-clockwise from the
nose, so +90 is the left ear), elevation and radius, and refuses a file whose receiver 0 is not the left ear
(+y): the rest of the package selects an ear by that index.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ..config import RAW_DIR

HRIR_DIR = RAW_DIR / "hutubs" / "hrirs"
KINDS = ("measured", "simulated")
RECEIVER = {"left": 0, "right": 1}


@dataclass(frozen=True)
class HRIRSet:
    """HRIRs of one subject: ir (directions, receivers, samples); angles in degrees, radius and receivers in m."""
    subject: str
    kind: str
    ir: np.ndarray
    fs: float
    azimuth: np.ndarray
    elevation: np.ndarray
    radius: np.ndarray
    receivers: np.ndarray

    @property
    def n_directions(self) -> int:
        return len(self.azimuth)

    def ear(self, side: str) -> np.ndarray:
        """HRIRs of one ear, (directions, samples)."""
        return self.ir[:, RECEIVER[side], :]


def sofa_path(subject: str, kind: str, root=HRIR_DIR) -> Path:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    return Path(root) / f"{subject}_{kind}.sofa"


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        return _text(value.ravel()[0]) if value.size else ""
    return str(value)


def _attr(dataset, name: str) -> str:
    return _text(dataset.attrs[name]).strip().lower() if name in dataset.attrs else ""


def spherical(xyz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Azimuth and elevation in degrees and radius of Cartesian points (x to the nose, y to the left ear)."""
    p = np.asarray(xyz, float)
    r = np.linalg.norm(p, axis=-1)
    az = np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360.0
    el = np.degrees(np.arcsin(np.clip(p[..., 2] / np.maximum(r, 1e-12), -1.0, 1.0)))
    return az, el, r


def cartesian(azimuth, elevation, radius) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    r = np.asarray(radius, float)
    return np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], axis=-1)


def read_sofa(path, subject: str = "", kind: str = "") -> HRIRSet:
    """One SimpleFreeFieldHRIR file."""
    with h5py.File(path, "r") as f:
        conventions = _text(f.attrs.get("SOFAConventions", ""))
        if conventions != "SimpleFreeFieldHRIR":
            raise ValueError(f"{path}: SOFAConventions {conventions!r}, expected SimpleFreeFieldHRIR")
        ir = np.asarray(f["Data.IR"][()], float)
        fs = np.asarray(f["Data.SamplingRate"][()], float).ravel()
        src = f["SourcePosition"]
        pos = np.asarray(src[()], float).reshape(-1, 3)
        src_type, src_units = _attr(src, "Type"), _attr(src, "Units")
        rec = f["ReceiverPosition"]
        receivers = np.asarray(rec[()], float)
        rec_type = _attr(rec, "Type")
        name = _text(f.attrs.get("ListenerShortName", ""))
    if ir.ndim != 3:
        raise ValueError(f"{path}: Data.IR has shape {ir.shape}, expected (directions, receivers, samples)")
    if fs.size != 1 or not fs[0] > 0:
        raise ValueError(f"{path}: expected one positive sampling rate, got {fs}")
    if len(pos) == 1 and len(ir) > 1:
        pos = np.repeat(pos, len(ir), axis=0)
    if len(pos) != len(ir):
        raise ValueError(f"{path}: {len(pos)} source positions for {len(ir)} measurements")
    if src_type == "cartesian":
        az, el, r = spherical(pos)
    elif src_type == "spherical" and src_units.startswith("degree"):
        az, el, r = pos[:, 0] % 360.0, pos[:, 1], pos[:, 2]
    else:
        raise ValueError(f"{path}: source positions of type {src_type!r} in {src_units!r}")
    if rec_type not in ("", "cartesian"):
        raise ValueError(f"{path}: receiver positions of type {rec_type!r}")
    receivers = receivers.reshape(receivers.shape[0], 3, -1)[..., 0]
    if ir.shape[1] != 2 or len(receivers) != 2:
        raise ValueError(f"{path}: expected two receivers, got {ir.shape[1]}")
    if not receivers[0, 1] > 0 > receivers[1, 1]:
        raise ValueError(f"{path}: receiver 0 must be the left ear (+y), receivers are {receivers.tolist()}")
    if subject and name and name.lower() != f"pp{int(subject[2:])}":
        raise ValueError(f"{path}: ListenerShortName {name!r} does not belong to {subject}")
    return HRIRSet(subject=subject or name, kind=kind, ir=ir, fs=float(fs[0]), azimuth=az, elevation=el, radius=r,
                   receivers=receivers)


def load_hrirs(subject: str, kind: str, root=HRIR_DIR) -> HRIRSet:
    """Measured or simulated HRIRs of a subject (pp02 ...), as unpacked by fetch_hrirs.py."""
    return read_sofa(sofa_path(subject, kind, root), subject=subject, kind=kind)
