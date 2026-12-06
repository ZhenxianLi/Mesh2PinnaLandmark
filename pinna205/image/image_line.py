"""The image line at inference, and the bundle it loads.

    from pinna205.image.image_line import ImageLine
    line = ImageLine()                     # bundle in MODEL_DIR/image
    points = line.predict(ear)             # ear: an EarCrop or a cached ear; (n_landmarks, 3), canonical frame

Inference runs in two stages. The crop-pose groups render the ear as it lies in the canonical frame of the ear
cache, and the first-stage combiner merges their estimates. For every canonical-pose group, that estimate gives
the similarity transform onto the group's reference shape; the ear is moved by it, rendered from the group's
view, and the lifted landmarks are moved back. The final combiner then merges all groups.

The bundle holds bundle.npz (schema name, group names, both combiners) and one <group>.pt per group (weights in
half precision, training settings, view, frame, centre of rotation and, for a canonical-pose group, its
reference shape). It is an inference bundle: its networks, shape models and weight tables are estimated from all
ears, so scoring it on these ears is not a test; cross-validated figures come from the out-of-fold runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config import MODEL_DIR
from ..schema import SCHEMA
from ..shape import Rigid
from .combine import Combiner
from .frame import Frame
from .render import View, posed, render
from .ssm2d import similarity
from .train import POSES, Trainer

BUNDLE_DIR = MODEL_DIR / "image"


def checkpoint(trainer: Trainer, group: str, pose: str, view: View, frame: Frame, centre, samples_per_px: float,
               reference=None) -> dict:
    """Everything needed to rebuild a group at inference, in types that torch.load(weights_only=True) reads."""
    if pose not in POSES:
        raise ValueError(f"pose must be one of {POSES}")
    st = trainer.state()
    st.update(group=group, pose=pose, view=[float(view.theta), float(view.phi)],
              frame=[float(v) for v in frame.as_array()], centre=[float(v) for v in centre],
              samples_per_px=float(samples_per_px),
              reference=[] if reference is None else np.asarray(reference, float).tolist())
    return st


@dataclass
class GroupModel:
    name: str
    pose: str
    view: View
    frame: Frame
    centre: np.ndarray
    samples_per_px: float
    reference: np.ndarray | None
    trainer: Trainer

    @classmethod
    def load(cls, path, device: torch.device | None = None) -> "GroupModel":
        st = torch.load(path, map_location="cpu", weights_only=True)
        ref = np.asarray(st["reference"], float)
        if st["pose"] == "canonical" and ref.shape != (SCHEMA.n_landmarks, 3):
            raise ValueError(f"{path}: a canonical-pose group needs its reference shape")
        return cls(str(st["group"]), str(st["pose"]), View(*st["view"]), Frame.from_array(st["frame"]),
                   np.asarray(st["centre"], float), float(st["samples_per_px"]),
                   ref if st["pose"] == "canonical" else None, Trainer.from_state(st, device))

    def predict(self, mesh, transform: Rigid | None = None, tta: int | None = None) -> np.ndarray:
        R = self.view.R()
        depth, normal, mask = render(posed(mesh, transform), self.frame, R, self.centre, self.samples_per_px)
        return self.trainer.predict_points(depth, normal, mask, self.frame, R, self.centre, transform, tta)[0]


class ImageLine:
    def __init__(self, bundle_dir=BUNDLE_DIR, device: str | None = None, tta: int | None = None) -> None:
        bundle_dir = Path(bundle_dir)
        b = dict(np.load(bundle_dir / "bundle.npz", allow_pickle=False))
        if str(b["schema"]) != SCHEMA.name:
            raise ValueError(f"{bundle_dir} is a bundle for schema {b['schema']}, not {SCHEMA.name}")
        dev = torch.device(device) if device else None
        self.models = [GroupModel.load(bundle_dir / f"{g}.pt", dev) for g in (str(x) for x in b["groups"])]
        self.final = Combiner.from_arrays(b, "final_")
        self.first = Combiner.from_arrays(b, "first_") if "first_groups" in b else None
        self.tta = tta

    def predict(self, ear, return_groups: bool = False):
        """Landmarks (n_landmarks, 3) of an ear in the canonical frame; `ear` has a `mesh` in that frame."""
        mesh = ear.mesh
        pts = {m.name: m.predict(mesh, tta=self.tta) for m in self.models if m.pose == "crop"}
        canonical = [m for m in self.models if m.pose == "canonical"]
        if canonical:
            if self.first is None or not pts:
                raise ValueError("canonical-pose groups need the crop-pose groups and the first-stage combiner")
            first = self.first(pts, mesh)
            for m in canonical:
                pts[m.name] = m.predict(mesh, similarity(first, m.reference), tta=self.tta)
        out = self.final(pts, mesh)
        return (out, pts) if return_groups else out


def build_bundle(out_dir, checkpoints: dict, final: Combiner, first: Combiner | None = None) -> Path:
    """Write the bundle from the all-ear checkpoints of the groups ({group: path of final.pt}) and the
    combiners.

    Fails unless every group of the combiners has a checkpoint of this schema, the first stage holds only
    crop-pose groups, and a canonical-pose group comes with a first stage to pose the ear by.
    """
    out_dir = Path(out_dir)
    poses = {}
    for g in final.groups:
        if g not in checkpoints:
            raise ValueError(f"no checkpoint for group {g}")
        st = torch.load(checkpoints[g], map_location="cpu", weights_only=True)
        if st.get("schema") != SCHEMA.name or st.get("group") != g:
            raise ValueError(f"{checkpoints[g]}: schema {st.get('schema')}, group {st.get('group')}")
        poses[g] = st["pose"]
    if "canonical" in poses.values() and first is None:
        raise ValueError("canonical-pose groups need a first-stage combiner")
    if first is not None and any(poses.get(g) != "crop" for g in first.groups):
        raise ValueError("the first stage may hold crop-pose groups of the final combiner only")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.pt"), out_dir / "bundle.npz"]:
        old.unlink(missing_ok=True)                 # groups of an earlier bundle must not linger
    data = {"schema": SCHEMA.name, "groups": np.asarray(final.groups), **final.to_arrays("final_")}
    if first is not None:
        data.update(first.to_arrays("first_"))
    np.savez(out_dir / "bundle.npz", **data)
    for g in final.groups:
        st = torch.load(checkpoints[g], map_location="cpu", weights_only=True)
        st["net"] = {k: (v.half() if v.is_floating_point() else v) for k, v in st["net"].items()}
        torch.save(st, out_dir / f"{g}.pt")
    return out_dir
