"""Training and prediction of one view group of the image line.

A group is one network trained on the renders of one view (render.py). Training runs for a fixed budget of
optimizer steps rather than epochs, so the schedule does not depend on how many ears a fold holds: AdamW,
OneCycle, augmentation in the image plane (rotation, scale and shift; the depth relief follows the scale, the
normals follow the rotation), a random depth offset with noise, and cutout. A prediction averages the decoded
positions over a fixed set of test-time transforms, lifts them to 3D with the rendered depth plus the predicted
offset, and undoes the pose of the render, so it comes out in the canonical frame of the ear cache.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from ..config import REPO_ROOT, RUNS_DIR
from ..schema import SCHEMA
from ..shape import Rigid
from .frame import Frame
from .heatmap_net import apply_affine_uv, affine_matrices, get_device, random_affine, tta_transforms, warp
from .net import (DECODERS, DEPTH_SCALE, decode, depth_loss, heatmap_loss, make_input, make_net, n_channels,
                  read_maps, rotate_normals)
from .render import View, lift, project

GROUPS_FILE = REPO_ROOT / "configs" / "image_groups.json"
POSES = ("crop", "canonical")
RUNS = RUNS_DIR / "image"                                   # <group>/, combined/<name>/, canonical/
TRANSFORMS_FILE = RUNS / "canonical" / "transforms.npz"


@dataclass(frozen=True)
class TrainConfig:
    arch: str = "resunet34"
    channels: str = "dn"
    pretrained: bool = True       # ImageNet initialisation of the encoder
    steps: int = 3000             # optimizer steps
    batch: int = 16
    lr: float = 5e-4
    wd: float = 1e-4
    pct_start: float = 0.1        # share of the steps spent warming up (OneCycle)
    clip_grad: float = 5.0
    sigma_mm: float = 3.0         # width of the Gaussian targets
    coord_weight: float = 0.1     # weight of the soft-argmax term
    depth_head: bool = True
    depth_weight: float = 1.0
    occl_weight: float = 1.0      # loss weight of a landmark hidden behind the rendered surface
    occl_mm: float = 1.0          # how far behind the rendered surface a landmark counts as hidden
    rot_deg: float = 10.0
    scale_pct: float = 8.0
    trans_mm: float = 4.0
    depth_jitter: float = 2.0     # mm
    noise: float = 0.02           # depth noise, DEPTH_SCALE units
    cutout: float = 0.0           # probability of blanking a random rectangle of a training image
    tta: int = 8
    decode: str = "centroid"
    decode_sigma: float = 0.0     # px of the DARK blur; 0: the target width
    seed: int = 0
    check_every: int = 500        # steps between checks on training images
    collapse_mm: float = 10.0
    restarts: int = 2

    def __post_init__(self) -> None:
        if self.decode not in DECODERS:
            raise ValueError(f"decode must be one of {DECODERS}")
        n_channels(self.channels)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown training settings {sorted(unknown)}")
        return cls(**d)


@dataclass(frozen=True)
class Group:
    """A view group: its pose, view, rendering settings and training settings."""
    name: str
    pose: str
    view: View
    px: float
    samples_per_px: float
    train: TrainConfig


def load_groups(path=GROUPS_FILE) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc["schema"] != SCHEMA.name:
        raise ValueError(f"{path} is for schema {doc['schema']}, not {SCHEMA.name}")
    return doc


def group(name: str, overrides: dict | None = None, path=GROUPS_FILE) -> Group:
    """Settings of a group: the defaults, then the group's own, then `overrides` (training settings only)."""
    doc = load_groups(path)
    if name not in doc["groups"]:
        raise KeyError(f"no group {name!r} in {path}")
    g = dict(doc["groups"][name])
    pose, view = g.pop("pose"), View(*(float(a) for a in g.pop("view")))
    if pose not in POSES:
        raise ValueError(f"{name}: pose must be one of {POSES}")
    cfg = TrainConfig.from_dict({**doc["defaults"], **g, **(overrides or {})})
    return Group(name, pose, view, float(doc["render"]["px"]), float(doc["render"]["samples_per_px"]), cfg)


class HeatmapCollapse(RuntimeError):
    """The heatmaps never formed. The output layer starts at zero; when the early gradients cannot break that
    symmetry the network stays at the all-zero map: the loss still falls, but the decoded positions stay far
    from every landmark. This shows within the first checks, so training restarts from another seed."""


def targets(points, depth, frame: Frame, R, centre, transforms=None,
            occl_mm: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image coordinates (N, K, 2), visibility (N, K) and depth offsets (N, K, DEPTH_SCALE units) of labels
    (N, K, 3) in renders (N, H, W) of one view; `transforms` are the poses the ears were rendered in."""
    points = np.asarray(points, float)
    UV = np.zeros(points.shape[:2] + (2,))
    VIS = np.zeros(points.shape[:2], bool)
    DOFF = np.zeros(points.shape[:2])
    for i, P in enumerate(points):
        if transforms is not None:
            P = transforms[i].apply(P)
        uv, y = project(P, frame, R, centre)
        d = frame.sample(depth[i], uv)
        UV[i], VIS[i], DOFF[i] = uv, (d - y) < occl_mm, (y - d) / DEPTH_SCALE
    return UV, VIS, DOFF


def _finite(P: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Rows of P that are not finite replaced by the fallback, or by the median of the finite rows: one lost
    point is better than a lost ear."""
    bad = ~np.isfinite(P).all(axis=1)
    if not bad.any():
        return P
    Q = P.copy()
    fb = np.asarray(fallback, float)[bad].copy()
    ok = np.isfinite(fb).all(axis=1)
    fb[~ok] = np.median(P[~bad], axis=0) if (~bad).any() else 0.0
    Q[bad] = fb
    return Q


class Trainer:
    """One heatmap network with its training loop and test-time prediction."""

    def __init__(self, cfg: TrainConfig, in_ch: int, px: float, n_landmarks: int = SCHEMA.n_landmarks,
                 device: torch.device | None = None) -> None:
        self.cfg, self.in_ch, self.px, self.K = cfg, in_ch, float(px), n_landmarks
        self.device = device or get_device()
        self.out_ch = 2 * n_landmarks if cfg.depth_head else n_landmarks
        self.sigma_px = cfg.sigma_mm / self.px
        self.seed = cfg.seed
        self.steps_done = 0
        self.history: list[dict] = []
        self._build(cfg.pretrained)

    def _build(self, pretrained: bool) -> None:
        torch.manual_seed(self.seed)
        self.net = make_net(self.cfg.arch, self.in_ch, self.out_ch, pretrained).to(self.device)

    # ------------------------------------------------------------------ training
    def fit(self, X: np.ndarray, UV: np.ndarray, VIS: np.ndarray | None = None, DOFF: np.ndarray | None = None,
            log=print) -> None:
        """X (N, C, H, W) inputs, UV (N, K, 2) targets, VIS (N, K), DOFF (N, K) depth offsets."""
        for attempt in range(self.cfg.restarts + 1):
            try:
                return self._fit(X, UV, VIS, DOFF, log)
            except HeatmapCollapse as exc:
                if attempt == self.cfg.restarts:
                    raise
                self.seed += 1000
                log(f"{exc}; restarting with seed {self.seed}")
                self._build(self.cfg.pretrained)

    def _fit(self, X, UV, VIS, DOFF, log) -> None:
        cfg = self.cfg
        if cfg.depth_head and DOFF is None:
            raise ValueError("the depth head needs depth-offset targets")
        rng = np.random.default_rng(self.seed)
        N, C, H, W = X.shape
        Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(self.device)
        UV = np.asarray(UV, np.float64)
        visible = np.ones(UV.shape[:2], bool) if VIS is None else np.asarray(VIS, bool)
        Wt = np.where(visible, 1.0, cfg.occl_weight).astype(np.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(cfg.steps, 1),
                                                    pct_start=cfg.pct_start)
        monitor = rng.choice(N, size=min(N, 8), replace=False)
        self.steps_done, self.history = 0, []
        t0, tot, seen = time.time(), 0.0, 0
        while self.steps_done < cfg.steps:
            perm = rng.permutation(N)
            for i in range(0, N, cfg.batch):
                if self.steps_done >= cfg.steps:
                    break
                self.net.train()
                idx = perm[i:i + cfg.batch]
                loss = self._step(Xt[idx], UV[idx], Wt[idx], None if DOFF is None else DOFF[idx], H, W, rng)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.clip_grad)
                opt.step()
                sched.step()
                self.steps_done += 1
                tot, seen = tot + loss.item() * len(idx), seen + len(idx)
                s = self.steps_done
                if s % cfg.check_every == 0 or s == cfg.steps:
                    err = self.uv_error(X[monitor], UV[monitor])
                    self.history.append({"step": s, "loss": tot / seen, "train_uv_mm": err})
                    log(f"step {s}/{cfg.steps} loss {tot / seen:.4f} uv error on training images {err:.3f} mm "
                        f"({(time.time() - t0) / 60:.1f} min)")
                    tot, seen = 0.0, 0
                    if err > cfg.collapse_mm and s <= 2 * cfg.check_every and s < cfg.steps:
                        raise HeatmapCollapse(f"step {s}: uv error {err:.1f} mm on training images")

    def _step(self, xb: torch.Tensor, uv: np.ndarray, w: np.ndarray, doff, H: int, W: int,
              rng: np.random.Generator) -> torch.Tensor:
        cfg, B = self.cfg, len(xb)
        M, theta = random_affine(B, H, W, cfg.rot_deg, (1 - cfg.scale_pct / 100, 1 + cfg.scale_pct / 100),
                                 cfg.trans_mm / self.px, rng)
        xb = rotate_normals(warp(xb, theta), M, cfg.channels)
        sc = np.hypot(M[:, 0, 0], M[:, 0, 1])                       # the in-plane scale of each sample
        sct = torch.as_tensor(sc, dtype=xb.dtype, device=self.device)
        off = torch.as_tensor(rng.uniform(-cfg.depth_jitter, cfg.depth_jitter, B) / DEPTH_SCALE,
                              dtype=xb.dtype, device=self.device)
        xb[:, 0] = xb[:, 0] * sct.view(B, 1, 1) + off.view(B, 1, 1) + torch.randn_like(xb[:, 0]) * cfg.noise
        for b in range(B):
            if rng.random() < cfg.cutout:
                h, wd = int(rng.uniform(0.1, 0.3) * H), int(rng.uniform(0.1, 0.3) * W)
                y0, x0 = rng.integers(0, H - h), rng.integers(0, W - wd)
                xb[b, :, y0:y0 + h, x0:x0 + wd] = 0.0
        uv_t = torch.as_tensor(apply_affine_uv(M, uv), dtype=xb.dtype, device=self.device)
        w_t = torch.as_tensor(w, device=self.device)
        out = self.net(xb)
        loss = heatmap_loss(out[:, :self.K], uv_t, self.sigma_px, self.px, cfg.coord_weight, w_t)
        if cfg.depth_head:
            tgt = torch.as_tensor(doff, dtype=xb.dtype, device=self.device) * sct.view(B, 1)
            loss = loss + cfg.depth_weight * depth_loss(out[:, self.K:], uv_t, tgt)
        return loss

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict(self, x: np.ndarray, tta: int | None = None, chunk: int = 4):
        """Input (C, H, W) -> positions (K, 2), confidences (K,), depth offsets in mm (K,) or None.

        Every test-time transform warps the input; its decoded positions are mapped back through the inverse
        warp and its offsets divided by its scale (the depth relief was scaled with the image)."""
        self.net.eval()
        cfg = self.cfg
        H, W = x.shape[-2:]
        trs = tta_transforms(cfg.tta if tta is None else tta)
        sigma = cfg.decode_sigma or self.sigma_px
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(self.device)
        uvs, confs, offs = [], [], []
        for c0 in range(0, len(trs), chunk):
            part = trs[c0:c0 + chunk]
            Ms, thetas = zip(*[affine_matrices(H, W, a, s, tx / self.px, ty / self.px)
                               for a, s, tx, ty in part])
            M = np.stack(Ms)
            xw = rotate_normals(warp(xt.expand(len(part), -1, -1, -1), np.stack(thetas)), M, cfg.channels)
            scale = torch.tensor([t[1] for t in part], dtype=xw.dtype, device=self.device)
            xw[:, 0] = xw[:, 0] * scale.view(-1, 1, 1)
            out = self.net(xw).float().cpu().numpy()
            for k, (_, s, _, _) in enumerate(part):
                uv, conf = decode(out[k, :self.K], mode=cfg.decode, sigma_px=sigma)
                if cfg.depth_head:
                    offs.append(read_maps(out[k, self.K:], uv) * DEPTH_SCALE / s)
                h = np.concatenate([uv, np.ones((len(uv), 1))], axis=1)
                uvs.append((np.linalg.inv(M[k]) @ h.T).T[:, :2])
                confs.append(conf)
        return np.mean(uvs, 0), np.mean(confs, 0), (np.mean(offs, 0) if offs else None)

    def uv_error(self, X: np.ndarray, UV: np.ndarray) -> float:
        """Mean image-plane error in mm, without test-time transforms."""
        return float(np.mean([np.linalg.norm(self.predict(x, tta=1)[0] - uv, axis=1).mean() * self.px
                              for x, uv in zip(X, UV)]))

    def predict_points(self, depth, normal, mask, frame: Frame, R, centre, transform: Rigid | None = None,
                       tta: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(landmarks (K, 3) in the canonical frame, confidences (K,)) of one render."""
        uv, conf, off = self.predict(make_input(depth, normal, mask, self.cfg.channels), tta)
        plain = lift(uv, depth, frame, R, centre)
        p = plain if off is None else lift(uv, depth, frame, R, centre, off)
        if transform is not None:
            inv = transform.inverse()
            p, plain = inv.apply(p), inv.apply(plain)
        return _finite(p, plain), conf

    # ------------------------------------------------------------------ checkpoints
    def state(self) -> dict:
        return {"net": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "config": asdict(self.cfg), "seed_used": self.seed, "in_ch": self.in_ch, "px": self.px,
                "n_landmarks": self.K, "schema": SCHEMA.name, "steps_done": self.steps_done}

    @classmethod
    def from_state(cls, st: dict, device: torch.device | None = None) -> "Trainer":
        if st.get("schema") != SCHEMA.name:
            raise ValueError(f"checkpoint for schema {st.get('schema')}, not {SCHEMA.name}")
        cfg = TrainConfig.from_dict({**st["config"], "pretrained": False})
        tr = cls(cfg, int(st["in_ch"]), float(st["px"]), int(st["n_landmarks"]), device)
        tr.net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in st["net"].items()})
        tr.net.eval()
        return tr
