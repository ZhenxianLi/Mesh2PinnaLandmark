"""DiffusionNet with landmark heads.

Each DiffusionNet block (Sharp et al., ACM TOG 2022) does three things:
  1. learned diffusion: every channel is smoothed over the surface by heat flow for its own learned time; small
     times are local, large ones global. It runs in the Laplacian eigenbasis, so it does not depend on how the
     mesh is triangulated;
  2. spatial gradient features: learned inner products between the tangent gradients of the channels, the only
     part that sees direction on the surface and can tell along a ridge from across it;
  3. a per-vertex MLP that mixes the channels.

The input is the geometry of the ear (centred position, normal, curvature; GEOMETRY_CHANNELS) and, for the
heads that refine a prior, one Gaussian bump per landmark around the stage-A prior. Three heads read the
per-vertex features:
  scratch   one logit per vertex and landmark; the landmark is the mass-weighted soft-argmax of its heatmap over
            the whole surface, which lands between vertices and is differentiable, so the loss can be the
            error measure itself. No prior is given: the network locates every landmark from the surface.
  displace  surface features pooled in a small window around each prior landmark; an MLP regresses a bounded
            offset from the prior.
  heatmap   the soft-argmax restricted to a window around the prior, as an exact residual on the prior.

On Apple MPS some reductions over a long vertex axis return wrong values; the chunked forms below route around
them. They are switched on for tensors on MPS, and anywhere with P205_CHUNKED=1 (P205_CHUNKED=0 turns them off
everywhere). Elsewhere they would only add kernel launches.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import SCHEMA

GEOMETRY_CHANNELS = 7       # centred position (3), unit normal (3), curvature (1)
POSITION_SCALE = 30.0       # mm; brings the centred coordinates of an ear to order one
HEADS = ("scratch", "displace", "heatmap")
CHUNKED = os.environ.get("P205_CHUNKED")
CHUNK = 8192


@dataclass
class ModelConfig:
    head: str = "displace"
    n_landmarks: int = SCHEMA.n_landmarks
    width: int = 128
    n_blocks: int = 4
    k_eig: int = 128
    dropout: float = 0.0
    prior_sigma: float = 1.5            # mm, width of the prior bumps and of the window of the heatmap head
    pool_sigma: float = 2.0             # mm, width of the pooling window of the displacement head
    max_shift: float = 6.0              # mm, bound on each coordinate of the offset of the displacement head
    softmax_temperature: float = 1.0
    # Gain of the residual soft-argmax of the heatmap head: without it the decoded point moves so little per
    # unit logit that the loss is starved of gradient and the network stays at the prior.
    displacement_gain: float = 10.0
    # Logits are squashed to [-logit_scale, logit_scale]: unbounded logits over tens of thousands of vertices
    # give the softmax Jacobian exploding norms, which under a warm-up schedule turn into NaN.
    logit_scale: float = 12.0

    def __post_init__(self) -> None:
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, not {self.head!r}")

    @property
    def uses_prior(self) -> bool:
        return self.head != "scratch"

    @property
    def in_channels(self) -> int:
        return GEOMETRY_CHANNELS + (self.n_landmarks if self.uses_prior else 0)

    def to_dict(self) -> dict:
        return asdict(self)


def _chunked(t: torch.Tensor) -> bool:
    if CHUNKED is not None:
        return CHUNKED != "0"
    return t.device.type == "mps"


def reduce_mm(a_t: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a_t.T @ b, the reduction over the long (vertex) axis split into chunks where needed.

    On MPS a matmul whose reduction axis is long can return a wrong result when the left operand is mostly near
    zero, which is exactly a Gaussian pooling window over a whole ear; accumulating chunk by chunk is correct.
    """
    if not _chunked(a_t) or a_t.shape[0] <= CHUNK:
        return a_t.T @ b
    out = None
    for j in range(0, a_t.shape[0], CHUNK):
        part = a_t[j:j + CHUNK].T @ b[j:j + CHUNK]
        out = part if out is None else out + part
    return out


class ChunkedLinear(nn.Linear):
    """nn.Linear whose weight-gradient reduction over the vertex axis is accumulated in row chunks.

    The weight gradient of a Linear applied to (V, C) features is grad_out.T @ input, a reduction over V that
    MPS can get wrong for large V with structured activations. Applying the layer to row chunks makes autograd
    accumulate it chunk by chunk. The forward result is unchanged.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not _chunked(x) or x.dim() != 2 or x.shape[0] <= CHUNK
                or not (x.requires_grad or self.weight.requires_grad)):
            return super().forward(x)
        return torch.cat([super(ChunkedLinear, self).forward(x[j:j + CHUNK])
                          for j in range(0, x.shape[0], CHUNK)])


class LearnedDiffusion(nn.Module):
    """Diffuse every channel by its own learned time, in the spectral basis.

    The synthesis evecs @ (coeffs * decay) expands back to V rows, so the gradient of the diffusion times
    reduces over all vertices; it is done in row chunks where reductions must be chunked.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.linspace(-3.0, 1.0, channels))    # times stay positive, local to global

    def forward(self, x, evals, evecs, mass):
        t = torch.exp(self.log_t)                                          # (C,)
        coeffs = reduce_mm(evecs, x * mass[:, None])                       # (k, C)
        spectral = coeffs * torch.exp(-evals[:, None] * t[None, :])        # (k, C)
        V = evecs.shape[0]
        if not _chunked(evecs) or V <= CHUNK or not torch.is_grad_enabled():
            return evecs @ spectral
        return torch.cat([evecs[j:j + CHUNK] @ spectral for j in range(0, V, CHUNK)])


class SpatialGradientFeatures(nn.Module):
    """Learned inner products between channel gradients in the tangent plane.

    The 2D gradient is treated as a complex number g = gx + i gy and the feature is Re(conj(g) . (A g)), which
    does not change when the tangent basis of a vertex is rotated: any basis per vertex serves.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.A_re = ChunkedLinear(channels, channels, bias=False)
        self.A_im = ChunkedLinear(channels, channels, bias=False)

    def forward(self, gx, gy):
        ax = self.A_re(gx) - self.A_im(gy)
        ay = self.A_re(gy) + self.A_im(gx)
        return torch.tanh(gx * ax + gy * ay)


class DiffusionNetBlock(nn.Module):
    """One block: diffusion, gradient features, per-vertex MLP, residual.

    The activations are GELU rather than ReLU: on MPS the backward pass of Linear followed by ReLU can return a
    wrong gradient when many units are exactly zero, while GELU agrees with the CPU.
    """

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.diffusion = LearnedDiffusion(width)
        self.gradient = SpatialGradientFeatures(width)
        self.mlp = nn.Sequential(ChunkedLinear(3 * width, width), nn.GELU(), nn.Dropout(dropout),
                                 ChunkedLinear(width, width), nn.GELU(), ChunkedLinear(width, width))

    def forward(self, x, ops):
        diffused = self.diffusion(x, ops["evals"], ops["evecs"], ops["mass"])
        gx = torch.sparse.mm(ops["grad_x"], diffused)
        gy = torch.sparse.mm(ops["grad_y"], diffused)
        return x + self.mlp(torch.cat([x, diffused, self.gradient(gx, gy)], dim=-1))


class LandmarkDiffusionNet(nn.Module):
    """The backbone with both the heatmap head and the displacement head; the configured head is used."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.inp = ChunkedLinear(cfg.in_channels, cfg.width)
        self.blocks = nn.ModuleList([DiffusionNetBlock(cfg.width, cfg.dropout) for _ in range(cfg.n_blocks)])
        self.head = nn.Sequential(ChunkedLinear(cfg.width, cfg.width), nn.GELU(),
                                  ChunkedLinear(cfg.width, cfg.n_landmarks))
        # The offset is bounded by a tanh, so its sensitivity to the features stays bounded too, unlike the
        # Jacobian of a sharp soft-argmax.
        self.disp = nn.Sequential(nn.Linear(cfg.width + 3, cfg.width), nn.GELU(),
                                  nn.Linear(cfg.width, cfg.width), nn.GELU(), nn.Linear(cfg.width, 3))

    def backbone(self, features, ops):
        x = self.inp(features)
        for block in self.blocks:
            x = block(x, ops)
        return x

    def logits_from(self, x):
        return self.cfg.logit_scale * torch.tanh(self.head(x) / self.cfg.logit_scale)

    def forward(self, features, ops):
        """Per-vertex logits, (V, n_landmarks)."""
        return self.logits_from(self.backbone(features, ops))

    def pool(self, x, ops, points):
        """Mass-weighted Gaussian pool of the features around each point (independent of sampling density)."""
        d2 = torch.cdist(ops["xyz"], points) ** 2                            # (V, L)
        w = torch.exp(-d2 / (2.0 * self.cfg.pool_sigma ** 2)) * ops["mass"][:, None]
        w = w / w.sum(0, keepdim=True).clamp_min(1e-12)
        return reduce_mm(w, x)                                               # (L, W)

    def displace(self, features, ops, prior):
        """Prior plus a bounded per-landmark offset regressed from the features pooled around it; max_shift
        bounds every coordinate of the offset, so no single step can throw a landmark across the ear."""
        x = self.backbone(features, ops)
        local = torch.cat([self.pool(x, ops, prior), (prior - prior.mean(0, keepdim=True)) / POSITION_SCALE], 1)
        return prior + self.cfg.max_shift * torch.tanh(self.disp(local) / self.cfg.max_shift)

    def decode(self, logits, ops, prior=None):
        """Surface soft-argmax; with a prior, as an exact residual on it.

        A mass-weighted soft-argmax is the centroid of the surface under its weights, and on a curved ridge the
        centroid of even a small window lies off the ridge, so a plain windowed soft-argmax would degrade a good
        prior before anything is learned. The prediction is therefore prior + gain * (centroid(logits) -
        centroid(zero logits)): untrained, the two centroids cancel and the output is the prior exactly.
        """
        log_mass = torch.log(ops["mass"])[:, None]
        score = logits / self.cfg.softmax_temperature + log_mass
        if prior is None:
            return reduce_mm(F.softmax(score, dim=0), ops["xyz"])
        window = -(torch.cdist(ops["xyz"], prior) ** 2) / (2.0 * self.cfg.prior_sigma ** 2)
        centroid = reduce_mm(F.softmax(score + window, dim=0), ops["xyz"])
        baseline = reduce_mm(F.softmax(log_mass + window, dim=0), ops["xyz"])
        return prior + self.cfg.displacement_gain * (centroid - baseline)

    def outputs(self, features, ops, prior=None):
        """(landmarks (n_landmarks, 3), logits or None) of the configured head."""
        head = self.cfg.head
        if head == "displace":
            return self.displace(features, ops, prior), None
        logits = self(features, ops)
        return self.decode(logits, ops, prior if head == "heatmap" else None), logits

    def predict(self, features, ops, prior=None):
        return self.outputs(features, ops, prior)[0]

    def state_copy(self) -> dict:
        """The weights on the CPU as a true copy. On a CPU run detach().cpu() returns the same storage, so
        without the clone a stored snapshot would silently follow every later optimizer step."""
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}


def heatmaps(points, vertices, sigma: float):
    """One Gaussian bump per point over the vertices, (V, n_points); sigma in mm."""
    return torch.exp(-(torch.cdist(vertices, points) ** 2) / (2.0 * sigma ** 2))


def landmark_loss(pos, target, delta: float):
    """Huber loss of the per-landmark distance: quadratic within `delta` mm, linear beyond, so that one badly
    placed ear cannot dominate a step."""
    dist = (pos - target).norm(dim=-1)
    return F.huber_loss(dist, torch.zeros_like(dist), delta=delta), dist


def heatmap_loss(logits, ops, target, sigma: float):
    """Auxiliary loss of the heatmap logits against a Gaussian bump at the true landmark, mass-weighted; it
    keeps the heatmaps peaked near the truth early on, when the soft-argmax alone gives weak gradients."""
    weight = ops["mass"][:, None] / ops["mass"].mean()
    return F.binary_cross_entropy_with_logits(logits, heatmaps(target, ops["xyz"], sigma), weight=weight)


def average_states(states: list[dict]) -> dict:
    """Mean of state dicts of one architecture: floating tensors averaged, the others taken from the last."""
    first = states[0]
    return {k: (torch.stack([s[k].float() for s in states]).mean(0) if first[k].is_floating_point()
                else states[-1][k].clone()) for k in first}


def _float32(state: dict) -> dict:
    return {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}


def _save(path, doc: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save({"schema": SCHEMA.name, **doc}, tmp)
    os.replace(tmp, path)


def _load(path) -> dict:
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if doc.get("schema") != SCHEMA.name:
        raise ValueError(f"{path}: schema {doc.get('schema')}, expected {SCHEMA.name}")
    if doc.get("canon_ref") is not None:
        doc["canon_ref"] = doc["canon_ref"].numpy()
    return doc


def _ref(canon_ref):
    return None if canon_ref is None else torch.as_tensor(canon_ref, dtype=torch.float64)


def save_checkpoint(path, state: dict, canon_ref=None, half: bool = False, **info) -> None:
    """Weights of one model with the schema and, when the model works in the canonical pose, its canonical
    reference; `half` stores floating tensors in float16."""
    if half:
        state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    _save(path, {"state": state, "canon_ref": _ref(canon_ref), **info})


def load_checkpoint(path) -> dict:
    """A checkpoint written by `save_checkpoint`, weights in float32; refuses one of another schema."""
    ck = _load(path)
    ck["state"] = _float32(ck["state"])
    return ck


def save_snapshots(path, snapshots: dict, canon_ref=None) -> None:
    """Weights stored at several epochs of one training run, {epoch: state}."""
    epochs = sorted(snapshots)
    _save(path, {"epochs": epochs, "states": [snapshots[e] for e in epochs], "canon_ref": _ref(canon_ref)})


def load_snapshots(path) -> tuple[dict, object]:
    """({epoch: state in float32}, canonical reference or None) of a file written by `save_snapshots`."""
    doc = _load(path)
    return {int(e): _float32(s) for e, s in zip(doc["epochs"], doc["states"])}, doc.get("canon_ref")
