"""Building blocks of heatmap regression: Gaussian targets, soft-argmax, image-plane affine warps and the
fixed set of test-time transforms.

Coordinates are continuous pixel coordinates with pixel centres at i + 0.5 (frame.py). A warp is described
twice: by the forward pixel-space matrix M (3, 3) that moves image coordinates, uv_out = M uv_in, and by the
matching `theta` of torch's affine_grid / grid_sample (align_corners=False), which maps output to input in
normalised coordinates. Targets and predictions are carried through M, images through theta.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with batch norm and ReLU."""

    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                               nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


def gaussian_heatmaps(uv: torch.Tensor, H: int, W: int, sigma: float) -> torch.Tensor:
    """uv (B, K, 2) pixel coordinates -> (B, K, H, W) Gaussian targets with unit peak."""
    ys = torch.arange(H, device=uv.device, dtype=uv.dtype) + 0.5
    xs = torch.arange(W, device=uv.device, dtype=uv.dtype) + 0.5
    dx = xs.view(1, 1, 1, W) - uv[..., 0].view(*uv.shape[:2], 1, 1)
    dy = ys.view(1, 1, H, 1) - uv[..., 1].view(*uv.shape[:2], 1, 1)
    return torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2))


def soft_argmax(heat: torch.Tensor, beta: float = 20.0) -> torch.Tensor:
    """(B, K, H, W) -> (B, K, 2) expected pixel coordinate under softmax(beta * heat)."""
    B, K, H, W = heat.shape
    p = torch.softmax(heat.reshape(B, K, -1) * beta, dim=-1).reshape(B, K, H, W)
    xs = torch.arange(W, device=heat.device, dtype=heat.dtype) + 0.5
    ys = torch.arange(H, device=heat.device, dtype=heat.dtype) + 0.5
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


def affine_matrices(H: int, W: int, angle_deg: float, scale: float, tx: float, ty: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Forward pixel-space affine M (3, 3) about the image centre (rotation, scale, then a shift in pixels) and
    the matching grid_sample theta (2, 3)."""
    S = np.array([[2.0 / W, 0.0, -1.0], [0.0, 2.0 / H, -1.0], [0.0, 0.0, 1.0]])    # pixel -> normalised
    a = math.radians(angle_deg)
    c = np.array([W / 2, H / 2])
    R = scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    m = np.eye(3)
    m[:2, :2] = R
    m[:2, 2] = c - R @ c + np.array([tx, ty])
    return m, np.linalg.inv(S @ m @ np.linalg.inv(S))[:2]


def random_affine(B: int, H: int, W: int, rot_deg: float, scale: tuple[float, float], trans_px: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample forward matrices M (B, 3, 3) and grid_sample thetas (B, 2, 3), drawn uniformly."""
    M, theta = np.zeros((B, 3, 3)), np.zeros((B, 2, 3))
    for b in range(B):
        M[b], theta[b] = affine_matrices(H, W, rng.uniform(-rot_deg, rot_deg), rng.uniform(*scale),
                                         *rng.uniform(-trans_px, trans_px, 2))
    return M, theta


def warp(x: torch.Tensor, theta) -> torch.Tensor:
    """Images (B, C, H, W) resampled through thetas (B, 2, 3); the border value extends outwards."""
    t = torch.as_tensor(np.asarray(theta), dtype=x.dtype, device=x.device)
    grid = F.affine_grid(t, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def apply_affine_uv(M: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """uv (B, K, 2) moved by M (B, 3, 3)."""
    h = np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], -1)
    return np.einsum("bij,bkj->bki", M, h)[..., :2]


def tta_transforms(n: int) -> list[tuple[float, float, float, float]]:
    """Deterministic small (angle deg, scale, tx mm, ty mm) perturbations for test-time augmentation; the
    identity comes first, so n = 1 means no augmentation."""
    angles = [-6.0, 6.0, -3.0, 3.0, -8.0, 8.0, -4.5, 4.5]
    shifts = [(1.5, -1.5), (-1.5, 1.5), (1.5, 1.5), (-1.5, -1.5),
              (0.0, 2.0), (0.0, -2.0), (2.0, 0.0), (-2.0, 0.0)]
    scales = [1.04, 0.96, 1.0, 1.0, 1.03, 0.97, 1.0, 1.0]
    out = [(0.0, 1.0, 0.0, 0.0)]
    for i in range(min(max(n, 1) - 1, len(angles))):
        out.append((angles[i], scales[i], *shifts[i]))
    return out
