"""Heatmap networks for the ear renders, their inputs, losses and the decoding of their outputs.

  resunet34  ResNet-34 encoder (ImageNet weights when pretrained) with a U-Net decoder back to full resolution
  hrnet_w32  HRNet-W32 (timm) whose 1/4-resolution branch is decoded back to full resolution

A network puts out 2 K maps for K landmarks: K heatmaps, then K depth-offset maps when the depth head is on.
The offset of a landmark is read from its map at the landmark and added to the rendered depth there, so a
landmark that the visible surface does not carry (a rim seen at grazing incidence, a point down in a fold) is
still lifted to its own depth. Losses are in millimetres, so runs at different pixel sizes compare: the squared
heatmap error is scaled by px^2 and the soft-argmax term by px.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .frame import bilinear
from .heatmap_net import ConvBlock, gaussian_heatmaps, soft_argmax

DEPTH_SCALE = 15.0      # mm; the depth channel and the depth offsets are expressed in this unit
ARCHS = ("resunet34", "hrnet_w32")


def _zero_out(conv: nn.Conv2d) -> nn.Conv2d:
    """The output layer starts at zero, so every map starts flat and its peak grows out of the gradient of the
    target rather than out of random structure; a run whose peaks never form is caught during training
    (train.HeatmapCollapse)."""
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def _pad32(x: torch.Tensor) -> torch.Tensor:
    ph, pw = (-x.shape[-2]) % 32, (-x.shape[-1]) % 32
    return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x


class ResUNet(nn.Module):
    """ResNet-34 encoder, U-Net decoder back to the input resolution.

    The first convolution takes any number of channels: its ImageNet kernel is averaged over the colours and
    shared among the input channels with the same total gain, so the pretrained filters still see a signal of
    the scale they were trained on. The input is padded to a multiple of 32 (five stride-2 stages).
    """

    def __init__(self, in_ch: int, out_ch: int, pretrained: bool = True, dec: int = 32) -> None:
        super().__init__()
        import torchvision
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        conv1 = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * (3.0 / in_ch))
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d4 = ConvBlock(512 + 256, 256)
        self.d3 = ConvBlock(256 + 128, 128)
        self.d2 = ConvBlock(128 + 64, 64)
        self.d1 = ConvBlock(64 + 64, 64)
        self.d0 = ConvBlock(64 + in_ch, dec)
        self.out = _zero_out(nn.Conv2d(dec, out_ch, 1))

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        H, W = x.shape[-2:]
        xp = _pad32(x)
        s1 = self.stem(xp)
        s2 = self.l1(self.pool(s1))
        s3 = self.l2(s2)
        s4 = self.l3(s3)
        s5 = self.l4(s4)
        d = self.d4(torch.cat([self._up(s5, s4), s4], 1))
        d = self.d3(torch.cat([self._up(d, s3), s3], 1))
        d = self.d2(torch.cat([self._up(d, s2), s2], 1))
        d = self.d1(torch.cat([self._up(d, s1), s1], 1))
        d = self.d0(torch.cat([self._up(d, xp), xp], 1))
        return self.out(d)[..., :H, :W]


class HRNet(nn.Module):
    """HRNet-W32 backbone; its 1/4-resolution branch is upsampled and decoded with the input.

    HRNet keeps a high-resolution branch from start to end and exchanges information with the coarser branches
    throughout, where a U-Net passes position through a 1/32 bottleneck. The fusion of the branches needs an
    input whose sides are multiples of 32 (otherwise the upsampled branches come back a pixel apart), so the
    input is padded and the output cropped back.
    """

    def __init__(self, in_ch: int, out_ch: int, pretrained: bool = True, dec: int = 32,
                 variant: str = "hrnet_w32") -> None:
        super().__init__()
        import timm
        self.bb = timm.create_model(variant, pretrained=pretrained, features_only=True, in_chans=in_ch,
                                    out_indices=(1,))
        c = self.bb.feature_info.channels()[-1]
        self.d1 = ConvBlock(c, 64)
        self.d0 = ConvBlock(64 + in_ch, dec)
        self.out = _zero_out(nn.Conv2d(dec, out_ch, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        xp = _pad32(x)
        y = self.d1(self.bb(xp)[-1])
        y = F.interpolate(y, size=xp.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.d0(torch.cat([y, xp], 1)))[..., :H, :W]


def make_net(arch: str, in_ch: int, out_ch: int, pretrained: bool = True) -> nn.Module:
    """A network of ARCHS. Loading a trained checkpoint passes pretrained=False, so no weights are fetched."""
    if arch == "resunet34":
        return ResUNet(in_ch, out_ch, pretrained=pretrained)
    if arch == "hrnet_w32":
        return HRNet(in_ch, out_ch, pretrained=pretrained)
    raise ValueError(f"arch must be one of {ARCHS}, not {arch!r}")


# ---------------------------------------------------------------------- inputs

def n_channels(channels: str) -> int:
    """d: depth; n: the three normal components; m: the mask of covered pixels."""
    if set(channels) - set("dnm") or "d" not in channels:
        raise ValueError(f"channels must contain d and may add n and m, not {channels!r}")
    return 1 + (3 if "n" in channels else 0) + (1 if "m" in channels else 0)


def make_input(depth, normal, mask, channels: str = "dn") -> np.ndarray:
    """(C, H, W) float32 network input of one render.

    The depth is centred on its median over the covered pixels and scaled by DEPTH_SCALE: how far an ear stands
    out from the axis of the head says nothing about where its landmarks lie in the image. The clip bounds the
    filled background.
    """
    depth = np.asarray(depth, np.float32)
    mask = np.asarray(mask, bool)
    ref = np.median(depth[mask]) if mask.any() else np.median(depth)
    chans = [np.clip((depth - ref) / DEPTH_SCALE, -4.0, 4.0)]
    n_channels(channels)
    if "n" in channels:
        normal = np.asarray(normal, np.float32)
        chans += [normal[..., 0], normal[..., 1], normal[..., 2]]
    if "m" in channels:
        chans.append(mask.astype(np.float32))
    return np.stack(chans).astype(np.float32)


def rotate_normals(x: torch.Tensor, M: np.ndarray, channels: str) -> torch.Tensor:
    """After an in-plane image rotation by M, turn the (nx, nz) normal components to match.

    Rows run down along -z, so a rotation of the image by an angle a turns the (x, z) plane by -a.
    """
    if "n" not in channels:
        return x
    a = -np.arctan2(M[:, 1, 0], M[:, 0, 0])
    c = torch.as_tensor(np.cos(a), dtype=x.dtype, device=x.device).view(-1, 1, 1)
    s = torch.as_tensor(np.sin(a), dtype=x.dtype, device=x.device).view(-1, 1, 1)
    x = x.clone()
    nx, nz = x[:, 1].clone(), x[:, 3].clone()
    x[:, 1] = c * nx - s * nz
    x[:, 3] = s * nx + c * nz
    return x


# ---------------------------------------------------------------------- losses

def heatmap_loss(pred: torch.Tensor, uv: torch.Tensor, sigma_px: float, px: float, coord_weight: float,
                 weight: torch.Tensor | None = None) -> torch.Tensor:
    """Squared error to Gaussian targets plus an L1 term on the soft-argmax position, per landmark in mm units;
    pred (B, K, H, W), uv (B, K, 2), weight (B, K)."""
    H, W = pred.shape[-2:]
    target = gaussian_heatmaps(uv, H, W, sigma_px)
    per = ((pred - target) ** 2).sum((2, 3)) * (px ** 2) * 0.1
    coord = (soft_argmax(pred) - uv).abs().mean(-1) * px
    weight = torch.ones_like(per) if weight is None else weight
    return (weight * (per + coord_weight * coord)).sum() / weight.sum().clamp_min(1.0)


def sample_at(maps: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear value of map k at uv[:, k]: maps (B, K, H, W), uv (B, K, 2) -> (B, K)."""
    B, K, H, W = maps.shape
    grid = torch.stack([uv[..., 0] / W * 2 - 1, uv[..., 1] / H * 2 - 1], -1).reshape(B * K, 1, 1, 2)
    out = F.grid_sample(maps.reshape(B * K, 1, H, W), grid, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out.reshape(B, K)


def depth_loss(off_maps: torch.Tensor, uv: torch.Tensor, target: torch.Tensor, jitter_px: float = 1.0,
               n_jitter: int = 4) -> torch.Tensor:
    """L1 between the offset maps and the true offsets (DEPTH_SCALE units), read at the true position and at
    `n_jitter` positions up to `jitter_px` away: at inference the offset is read at the decoded position, which
    misses the landmark by about a pixel, so the map has to be right in that neighbourhood too."""
    losses = [(sample_at(off_maps, uv) - target).abs()]
    for _ in range(n_jitter):
        losses.append((sample_at(off_maps, uv + (torch.rand_like(uv) * 2 - 1) * jitter_px) - target).abs())
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------- decoding

DECODERS = ("centroid", "dark")


def read_maps(maps, uv) -> np.ndarray:
    """Value of map k (K, H, W) at uv[k] (K, 2)."""
    return bilinear(maps, np.asarray(uv, float)[:, None, :])[:, 0]


def decode(heat: np.ndarray, mode: str = "centroid", radius: int = 3,
           sigma_px: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """(K, H, W) heatmaps -> sub-pixel positions (K, 2) and confidences (K,), the peak values.

    centroid  intensity-weighted mean of the (2 radius + 1)^2 window around the peak pixel. The window is
              centred on the pixel, not on the mode, so the estimate is pulled towards the pixel centre by a
              fraction of a pixel; the averaging over test-time transforms spreads that bias out.
    dark      distribution-aware decoding (Zhang et al., CVPR 2020): the map is blurred with the Gaussian of
              the training targets, which suppresses the ripple a network prints around the peak without moving
              it, and one Newton step on its logarithm, exact for a Gaussian, lands on the mode.
    """
    if mode not in DECODERS:
        raise ValueError(f"decode must be one of {DECODERS}, not {mode!r}")
    K, H, W = heat.shape
    flat = heat.reshape(K, -1)
    am = flat.argmax(1)
    iy, ix = np.divmod(am, W)
    conf = flat[np.arange(K), am].astype(float)
    uv = np.stack([ix + 0.5, iy + 0.5], axis=1).astype(float)
    if mode == "dark":
        from scipy.ndimage import gaussian_filter
        sm = gaussian_filter(np.clip(heat.astype(np.float64), 0, None), sigma=(0, sigma_px, sigma_px),
                             mode="nearest")
        lp = np.log(np.maximum(sm, max(float(sm.max()) * 1e-9, 1e-12)))
        for k in range(K):
            y, x = int(iy[k]), int(ix[k])
            if not (1 <= y < H - 1 and 1 <= x < W - 1):
                continue
            L = lp[k]
            gx, gy = 0.5 * (L[y, x + 1] - L[y, x - 1]), 0.5 * (L[y + 1, x] - L[y - 1, x])
            hxx = L[y, x + 1] - 2.0 * L[y, x] + L[y, x - 1]
            hyy = L[y + 1, x] - 2.0 * L[y, x] + L[y - 1, x]
            hxy = 0.25 * (L[y + 1, x + 1] - L[y + 1, x - 1] - L[y - 1, x + 1] + L[y - 1, x - 1])
            det = hxx * hyy - hxy * hxy
            if not (hxx < 0 and det > 0):           # not a peak: keep the pixel centre
                continue
            dx, dy = -(hyy * gx - hxy * gy) / det, -(hxx * gy - hxy * gx) / det
            if abs(dx) <= 1.0 and abs(dy) <= 1.0:
                uv[k] = (x + 0.5 + dx, y + 0.5 + dy)
        return uv, conf
    for k in range(K):
        y0, y1 = max(iy[k] - radius, 0), min(iy[k] + radius + 1, H)
        x0, x1 = max(ix[k] - radius, 0), min(ix[k] + radius + 1, W)
        win = np.clip(heat[k, y0:y1, x0:x1].astype(np.float64), 0, None)
        if win.sum() > 0:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            uv[k] = ((xs + 0.5) * win).sum() / win.sum(), ((ys + 0.5) * win).sum() / win.sum()
    return uv, conf
