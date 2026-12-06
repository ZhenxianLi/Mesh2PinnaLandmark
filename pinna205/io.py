"""Readers of the benchmark data (head meshes in mm, 3D labels) and of files of predictions.

Every reader of a label goes through `load_label`, which reports the access to the fold guard.
"""
from __future__ import annotations

import numpy as np
import trimesh

from . import folds
from .config import DERIVED_DIR, RAW_DIR
from .landmarks import load_set, read_csv, save_set
from .schema import SCHEMA

MESH_DIR = RAW_DIR / "hutubs" / "meshes"
LABEL_DIR = DERIVED_DIR / "landmarks"
FRAMES = ("head", "canonical")    # canonical: right ears mirrored into the frame of a left ear


def split_ear(ear: str) -> tuple[str, str]:
    """(subject, side) of an ear name such as pp02_left."""
    subject, side = ear.rsplit("_", 1)
    return subject, side


def load_head(subject: str) -> trimesh.Trimesh:
    """Head mesh of a subject in mm (the published files are in metres)."""
    mesh = trimesh.load(MESH_DIR / f"{subject}.ply", process=False, force="mesh")
    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices, float) * 1000.0,
                           faces=np.asarray(mesh.faces), process=False)


def load_label(ear: str) -> np.ndarray:
    """Label of an ear, (n_landmarks, 3) in mm in the head frame."""
    folds.label_access(ear)
    return read_csv(LABEL_DIR / f"{ear}.csv")


def save_preds(path, ears, points, fold, frame: str = "canonical", **extra) -> None:
    """Predictions for a set of ears.

    `fold` gives, per ear, the fold whose model made the prediction: the ear's own fold for an out-of-fold
    prediction, -1 for a model trained on all folds. Other combinations are refused.
    """
    fold = np.asarray(fold, int)
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}")
    if fold.shape != (len(ears),):
        raise ValueError(f"{len(ears)} ears but fold {fold.shape}")
    _check_folds(ears, fold, path)
    save_set(path, ears, points, fold=fold, frame=frame, **extra)


def load_preds(path, frame: str = "canonical") -> dict:
    """Predictions written by `save_preds`, checked for schema, frame and folds."""
    d = load_set(path)
    if str(d.get("frame")) != frame:
        raise ValueError(f"{path}: frame {d.get('frame')}, expected {frame}")
    d["names"] = [str(n) for n in d["names"]]
    _check_folds(d["names"], d["fold"], path)
    if d["points"].shape[1:] != (SCHEMA.n_landmarks, 3):
        raise ValueError(f"{path}: points {d['points'].shape}")
    return d


def _check_folds(ears, fold, path) -> None:
    for e, f in zip(ears, fold):
        if f != -1 and f != folds.fold_of_ear(str(e)):
            raise ValueError(f"{path}: {e} predicted by the model of fold {f}, but it belongs to fold "
                             f"{folds.fold_of_ear(str(e))}")
