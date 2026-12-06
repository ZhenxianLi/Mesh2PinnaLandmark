"""PointNet++-style regression of the landmarks from the cropped ear, after O'Sullivan and Zafeiriou (2020).

The ear crop of the canonical frame is reduced to `Config.points` vertices by farthest point sampling, each with
its vertex normal. Three set-abstraction levels (Qi et al. 2017: centroids by farthest point sampling, a ball
query around each, a shared MLP on the neighbours, max pooling) and a global abstraction give one feature
vector, from which a fully connected head regresses the offsets of the landmarks from the mean shape of the
training ears. The last layer starts at zero, so the untrained network predicts the mean shape. All ears are
left ears in the canonical frame, so augmentation needs no mirror.

Estimated per fold, inside its guard and from the training ears only (`FoldStats`): the mean shape, the centre
and scale of the input points, and the scale of the offsets. Architecture, augmentation, optimiser and number of
epochs are fixed a priori (`Config`); the weights of the last epoch are used, so no epoch is chosen on a test
fold. Pure torch without compiled operators: the same code runs on a CPU and on a GPU.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import earset, folds
from ..config import CACHE_DIR
from ..schema import SCHEMA
from . import canonical_labels

POINT_CACHE = CACHE_DIR / "baselines" / "points"


@dataclass(frozen=True)
class Config:
    """Settings fixed before the experiments."""
    points: int = 4096
    # (centroids, ball radius in mm, neighbours, widths of the shared MLP) of the three set-abstraction levels
    levels: tuple = ((1024, 4.0, 32, (64, 64, 128)), (256, 8.0, 32, (128, 128, 256)),
                     (64, 16.0, 32, (256, 256, 512)))
    global_widths: tuple = (512, 1024)
    head_widths: tuple = (512, 256)
    dropout: float = 0.5
    epochs: int = 300
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    rot_deg: float = 5.0       # augmentation: rotation about each axis, uniform in +-rot_deg
    scale_pct: float = 5.0     # isotropic scaling about the centre of the fold, uniform in +-scale_pct percent
    jitter_mm: float = 0.1     # Gaussian noise on every point, clipped at three sigma; training only
    tta: int = 8               # poses averaged at test time (rotation and scaling); the first is the identity


def farthest_point_sample(xyz: torch.Tensor, m: int) -> torch.Tensor:
    """Indices (B, m) of a farthest point sample of xyz (B, N, 3).

    The sample starts at the point farthest from the centroid rather than at index 0, so the chosen points do
    not depend on the order of the input.
    """
    B, N, _ = xyz.shape
    if m > N:
        raise ValueError(f"cannot sample {m} of {N} points")
    rows = torch.arange(B, device=xyz.device)
    idx = torch.empty(B, m, dtype=torch.long, device=xyz.device)
    nearest = torch.full((B, N), float("inf"), dtype=xyz.dtype, device=xyz.device)
    far = ((xyz - xyz.mean(dim=1, keepdim=True)) ** 2).sum(-1).argmax(dim=1)
    for i in range(m):
        idx[:, i] = far
        nearest = torch.minimum(nearest, ((xyz - xyz[rows, far][:, None]) ** 2).sum(-1))
        far = nearest.argmax(dim=1)
    return idx


def gather(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Rows of points (B, N, C) at idx (B, ...): (B, ..., C)."""
    B, C = points.shape[0], points.shape[-1]
    flat = idx.reshape(B, -1, 1).expand(-1, -1, C)
    return torch.gather(points, 1, flat).reshape(*idx.shape, C)


def ball_query(xyz: torch.Tensor, centres: torch.Tensor, radius: float, k: int) -> torch.Tensor:
    """Indices (B, S, k) of the points of xyz (B, N, 3) nearest to each centre (B, S, 3), within `radius`.

    Slots that no point within the radius fills repeat the nearest point, which is the centre itself when the
    centres are points of xyz.
    """
    d = torch.cdist(centres, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    dist, idx = d.topk(min(k, xyz.shape[1]), dim=-1, largest=False)
    return torch.where(dist > radius, idx[..., :1].expand_as(idx), idx)


def _mlp(c: int, widths, conv, norm) -> nn.Sequential:
    layers = []
    for w in widths:
        layers += [conv(c, w, 1, bias=False), norm(w), nn.ReLU(inplace=True)]
        c = w
    return nn.Sequential(*layers)


class SetAbstraction(nn.Module):
    """Centroids by farthest point sampling, a ball query around each, a shared MLP on the neighbours (their
    offsets from the centroid in radii, with their features) and max pooling over the neighbours."""

    def __init__(self, centroids: int, radius: float, neighbours: int, in_features: int, widths) -> None:
        super().__init__()
        self.centroids, self.radius, self.neighbours = centroids, float(radius), neighbours
        self.mlp = _mlp(3 + in_features, widths, nn.Conv2d, nn.BatchNorm2d)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            idx = farthest_point_sample(xyz, min(self.centroids, xyz.shape[1]))
        centres = gather(xyz, idx)
        with torch.no_grad():
            nb = ball_query(xyz, centres, self.radius, self.neighbours)
        local = (gather(xyz, nb) - centres[:, :, None]) / self.radius
        h = self.mlp(torch.cat([local, gather(feats, nb)], dim=-1).permute(0, 3, 1, 2))
        return centres, h.amax(dim=-1).transpose(1, 2)


class GlobalAbstraction(nn.Module):
    """Shared MLP on all remaining points (position and feature) and max pooling: one vector per ear."""

    def __init__(self, in_features: int, widths) -> None:
        super().__init__()
        self.mlp = _mlp(3 + in_features, widths, nn.Conv1d, nn.BatchNorm1d)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([xyz, feats], dim=-1).transpose(1, 2)).amax(dim=-1)


class Network(nn.Module):
    """Offsets (B, n_landmarks, 3) from points (B, N, 3) and their normals; `scale` is the length in mm of one
    unit of the input, which converts the radii of `Config` into input units."""

    def __init__(self, cfg: Config = Config(), scale: float = 1.0,
                 n_landmarks: int = SCHEMA.n_landmarks) -> None:
        super().__init__()
        self.n_landmarks = n_landmarks
        c, levels = 3, []
        for centroids, radius, neighbours, widths in cfg.levels:
            levels.append(SetAbstraction(centroids, radius / scale, neighbours, c, widths))
            c = widths[-1]
        self.levels = nn.ModuleList(levels)
        self.glob = GlobalAbstraction(c, cfg.global_widths)
        head, c = [], cfg.global_widths[-1]
        for w in cfg.head_widths:
            head += [nn.Linear(c, w, bias=False), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                     nn.Dropout(cfg.dropout)]
            c = w
        self.head = nn.Sequential(*head)
        self.out = nn.Linear(c, 3 * n_landmarks)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, xyz: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        feats = normals
        for level in self.levels:
            xyz, feats = level(xyz, feats)
        return self.out(self.head(self.glob(xyz, feats))).view(-1, self.n_landmarks, 3)


@dataclass
class FoldStats:
    """What a fold estimates from data besides the weights (mm)."""
    mean_shape: np.ndarray     # (n_landmarks, 3): mean of the training labels
    centre: np.ndarray         # (3,): mean of the input points
    in_scale: float            # one unit of the network input: RMS distance of the input points from the centre
    out_scale: float           # one unit of the network output: RMS offset of the training labels from the mean

    @classmethod
    def fit(cls, points, labels) -> "FoldStats":
        P, L = np.asarray(points, float), np.asarray(labels, float)
        centre, mean_shape = P.mean(axis=(0, 1)), L.mean(axis=0)
        return cls(mean_shape=mean_shape, centre=centre,
                   in_scale=float(np.sqrt(((P - centre) ** 2).sum(-1).mean())),
                   out_scale=float(max(np.sqrt(((L - mean_shape) ** 2).sum(-1).mean()), 1e-6)))

    def to_dict(self) -> dict:
        return {"mean_shape": self.mean_shape.tolist(), "centre": self.centre.tolist(),
                "in_scale": self.in_scale, "out_scale": self.out_scale}

    @classmethod
    def from_dict(cls, d: dict) -> "FoldStats":
        return cls(np.asarray(d["mean_shape"], float), np.asarray(d["centre"], float), float(d["in_scale"]),
                   float(d["out_scale"]))


def rotation(angles: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (n, 3, 3), R = Rz Ry Rx, from angles (n, 3) about x, y and z in radians."""
    c, s = torch.cos(angles), torch.sin(angles)
    one, zero = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    Rx = torch.stack([one, zero, zero, zero, c[:, 0], -s[:, 0], zero, s[:, 0], c[:, 0]], -1).view(-1, 3, 3)
    Ry = torch.stack([c[:, 1], zero, s[:, 1], zero, one, zero, -s[:, 1], zero, c[:, 1]], -1).view(-1, 3, 3)
    Rz = torch.stack([c[:, 2], -s[:, 2], zero, s[:, 2], c[:, 2], zero, zero, zero, one], -1).view(-1, 3, 3)
    return Rz @ Ry @ Rx


class Regressor:
    """The network of one fold with its statistics; points, normals and landmarks in mm, canonical frame."""

    def __init__(self, stats: FoldStats, cfg: Config = Config(), device="cpu") -> None:
        self.stats, self.cfg, self.device = stats, cfg, torch.device(device)
        self.net = Network(cfg, scale=stats.in_scale).to(self.device)
        self._mean = torch.as_tensor(stats.mean_shape, dtype=torch.float32, device=self.device)
        self._centre = torch.as_tensor(stats.centre, dtype=torch.float32, device=self.device)

    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, np.float32), device=self.device)

    def forward(self, xyz: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        """Landmarks (B, n_landmarks, 3) in mm."""
        offsets = self.net((xyz - self._centre) / self.stats.in_scale, normals)
        return self._mean + self.stats.out_scale * offsets

    def pose(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Random rotations (n, 3, 3) and scales (n,) of the augmentation."""
        a = (torch.rand(n, 3, generator=generator) * 2 - 1) * math.radians(self.cfg.rot_deg)
        s = 1 + (torch.rand(n, generator=generator) * 2 - 1) * self.cfg.scale_pct / 100
        return rotation(a).to(self.device), s.to(self.device)

    def move(self, X: torch.Tensor, R: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """X (B, n, 3) rotated and scaled about the centre of the fold."""
        return s[:, None, None] * (X - self._centre) @ R.transpose(1, 2) + self._centre

    def loss(self, xyz, normals, target) -> torch.Tensor:
        """L1 loss in mm."""
        return (self.forward(xyz, normals) - target).abs().mean()

    def step(self, optimiser: torch.optim.Optimizer, xyz, normals, target) -> float:
        self.net.train()
        loss = self.loss(xyz, normals, target)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        return float(loss.detach())

    def fit(self, points, normals, labels, seed: int = 0, log=None) -> list[float]:
        """Train for `cfg.epochs` with AdamW and a cosine schedule; returns the mean training loss per epoch."""
        cfg = self.cfg
        X, N, Y = self._tensor(points), self._tensor(normals), self._tensor(labels)
        n = len(X)
        steps = max(1, math.ceil(n / cfg.batch))
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * steps)
        gen = torch.Generator().manual_seed(seed)
        history = []
        for epoch in range(cfg.epochs):
            t0, total = time.time(), 0.0
            for idx in torch.tensor_split(torch.randperm(n, generator=gen), steps):
                idx = idx.to(self.device)
                R, s = self.pose(len(idx), gen)
                noise = torch.randn(len(idx), *X.shape[1:], generator=gen) * cfg.jitter_mm
                noise = noise.clamp(-3 * cfg.jitter_mm, 3 * cfg.jitter_mm).to(self.device)
                xyz = self.move(X[idx], R, s) + noise
                total += self.step(opt, xyz, N[idx] @ R.transpose(1, 2), self.move(Y[idx], R, s)) * len(idx)
                sched.step()
            history.append(total / n)
            if log is not None:
                log(epoch, history[-1], time.time() - t0)
        return history

    @torch.no_grad()
    def predict(self, points, normals, tta: int | None = None, seed: int = 0) -> np.ndarray:
        """Landmarks (n, n_landmarks, 3) in mm, averaged over `tta` poses mapped back to the input frame."""
        self.net.eval()
        tta = self.cfg.tta if tta is None else tta
        X, N = self._tensor(points), self._tensor(normals)
        gen = torch.Generator().manual_seed(seed)
        out = torch.zeros(len(X), self.net.n_landmarks, 3, device=self.device)
        for t in range(max(1, tta)):
            if t == 0:
                R = torch.eye(3, device=self.device).expand(len(X), 3, 3)
                s = torch.ones(len(X), device=self.device)
            else:
                R, s = self.pose(len(X), gen)
            for chunk in torch.split(torch.arange(len(X), device=self.device), self.cfg.batch):
                Rc, sc = R[chunk], s[chunk]
                pred = self.forward(self.move(X[chunk], Rc, sc), N[chunk] @ Rc.transpose(1, 2))
                out[chunk] += (pred - self._centre) @ Rc / sc[:, None, None] + self._centre
        return (out / max(1, tta)).cpu().numpy().astype(float)

    def state(self) -> dict:
        return {"config": asdict(self.cfg), "stats": self.stats.to_dict(),
                "weights": {k: v.detach().cpu() for k, v in self.net.state_dict().items()}}

    @classmethod
    def from_state(cls, state: dict, device="cpu") -> "Regressor":
        cfg = Config(**{k: _tuples(v) for k, v in state["config"].items()})
        reg = cls(FoldStats.from_dict(state["stats"]), cfg, device)
        reg.net.load_state_dict(state["weights"])
        return reg


def _tuples(v):
    return tuple(_tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


def n_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def ear_points(ear: str, n: int = Config.points, cache_dir=POINT_CACHE,
               device="cpu") -> tuple[np.ndarray, np.ndarray]:
    """(points, normals), each (n, 3): farthest point sample of the vertices of the cached crop, with their
    vertex normals. Depends on the mesh only and is cached."""
    path = Path(cache_dir) / str(n) / f"{ear}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["points"], z["normals"]
    mesh = earset.CachedEar(ear, earset.cache_path(ear)).mesh
    V = np.asarray(mesh.vertices, float)
    idx = farthest_point_sample(torch.as_tensor(V, device=device)[None], n)[0].cpu().numpy()
    P, N = V[idx].astype(np.float32), np.asarray(mesh.vertex_normals, float)[idx].astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, points=P, normals=N)
    os.replace(tmp, path)
    return P, N


def train_fold(fold: int, ears, clouds: dict, cfg: Config = Config(), device="cpu", seed: int = 0,
               read=canonical_labels, log=None) -> tuple[Regressor, list[float]]:
    """The regressor of one fold, trained inside its guard on the training ears `ears`.

    `clouds` maps an ear to its (points, normals); `read` gives the canonical labels of a list of ears and
    reports them to the guard, so a held-out ear raises FoldLeak.
    """
    with folds.guard(fold):
        labels = read(ears)
        P = np.stack([clouds[e][0] for e in ears])
        N = np.stack([clouds[e][1] for e in ears])
        stats = FoldStats.fit(P, labels)
        torch.manual_seed(seed)
        reg = Regressor(stats, cfg, device)
        history = reg.fit(P, N, labels, seed=seed, log=log)
    return reg, history
