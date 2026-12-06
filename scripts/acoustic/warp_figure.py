"""One-row figure of a warp: base mesh, warped mesh, displacement, and a close-up where the contours meet.

    python scripts/acoustic/warp_figure.py EAR [--variant full] [--out PATH]

Panels, all seen from the side of the ear: the base mesh with the labels; the mesh warped by --variant with the
displaced landmarks (for full, across and along the prediction or its part, landmarks.npz of bem_warp.py; for a
perturbed variant such as across_100_s0 the displacement of perturbation_study.py); the length of the vertex
displacement; and a close-up of the base mesh around the landmark where the four contours come closest
together, with the labelled and the displaced contours. Writes RUNS_DIR/acoustic/figures/warp_<ear>_<variant>.png
(or --out).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from pinna205 import io  # noqa: E402
from pinna205.acoustic import design, mesh, warp  # noqa: E402
from pinna205.config import RUNS_DIR  # noqa: E402
from pinna205.schema import SCHEMA  # noqa: E402

OUT = RUNS_DIR / "acoustic"
LABEL, MOVED = "#c1121f", "#1d6fb8"


def displaced_landmarks(ear: str, variant: str, gt: np.ndarray) -> np.ndarray:
    d = OUT / "meshes" / ear
    if variant in ("full", "across", "along"):
        z = np.load(d / "landmarks.npz")
        full, across, along = warp.split(z["label"], z["prediction"])
        return gt + {"full": full, "across": across, "along": along}[variant]
    kind, rms, seed = design.parse_perturbation_variant(variant)
    length = json.loads((d / f"perturbation_{ear}.json").read_text())["correlation_length_mm"]
    return gt + warp.smooth_random(gt, rms, kind, seed, length)


def junction(gt: np.ndarray) -> int:
    """The landmark with the smallest sum of distances to the nearest landmark of every other contour."""
    ids = SCHEMA.contour_ids()
    cost = np.zeros(len(gt))
    for k in range(len(SCHEMA.contours)):
        d = np.linalg.norm(gt[:, None] - gt[ids == k][None], axis=-1).min(1)
        cost += np.where(ids == k, 0.0, d)
    return int(np.argmin(cost))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ear")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    d = OUT / "meshes" / a.ear
    bem = mesh.BemMesh.load(d / "base.npz")
    V, F = bem.vertices, bem.faces
    W = np.load(d / f"{a.variant}.npz")["vertices"]
    gt = io.load_label(a.ear)
    moved = displaced_landmarks(a.ear, a.variant, gt)
    s = 1.0 if bem.side == "left" else -1.0

    def uv(P):
        return np.stack([-s * P[..., 0], P[..., 2]], -1)

    g2 = uv(gt)
    lo, hi = g2.min(0) - 9.0, g2.max(0) + 9.0
    fc = uv(V[F].mean(1))
    Fs = F[np.all((fc > lo - 3) & (fc < hi + 3), axis=1) & (s * V[F].mean(1)[:, 1] > 0)]
    light = np.array([0.35, s, 0.55]) / np.linalg.norm([0.35, 1.0, 0.55])

    def draw(ax, X, faces, colors=None, edges="none", window=(lo, hi)):
        tri = X[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        order = np.argsort(s * tri.mean(1)[:, 1])
        if colors is None:
            sh = 0.25 + 0.75 * np.clip(np.abs(n @ light), 0, 1)
            colors = np.stack([sh * 0.93, sh * 0.80, sh * 0.72, np.ones_like(sh)], 1)
        ax.add_collection(PolyCollection(uv(tri[order]), facecolors=colors[order], edgecolors=edges,
                                         linewidths=0.2, rasterized=True))
        ax.set_aspect("equal")
        ax.set_xlim(window[0][0], window[1][0])
        ax.set_ylim(window[0][1], window[1][1])
        ax.set_xticks([])
        ax.set_yticks([])

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    asp = (hi[1] - lo[1]) / (hi[0] - lo[0])
    width, pw = 7.0, 0.215
    fig = plt.figure(figsize=(width, pw * width * asp / 0.96))
    axs = [fig.add_axes([x, 0.02, pw, 0.96]) for x in (0.0, 0.228, 0.456, 0.785)]
    draw(axs[0], V, Fs)
    axs[0].scatter(*g2.T, s=2.2, c=LABEL, zorder=5, linewidths=0)
    draw(axs[1], W, Fs)
    axs[1].scatter(*uv(moved).T, s=2.2, c=MOVED, zorder=5, linewidths=0)
    shift = np.linalg.norm(W - V, axis=1)
    vmax = max(float(np.ceil(shift[Fs].mean(1).max() * 2) / 2), 0.5)
    cmap = plt.get_cmap("viridis")
    draw(axs[2], W, Fs, colors=cmap(shift[Fs].mean(1) / vmax))
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax)),
                      cax=fig.add_axes([0.456 + pw + 0.008, 0.12, 0.012, 0.76]))
    cb.set_label("displacement (mm)", labelpad=2)
    cb.ax.tick_params(length=2, pad=1.5)
    centre = uv(gt[junction(gt)])
    half = np.array([12.0, 12.0 * asp])
    win = (centre - half, centre + half)
    near = Fs[np.all(np.abs(uv(V[Fs].mean(1)) - centre) < half + 3, axis=1)]
    draw(axs[3], V, near, edges=(1, 1, 1, 0.55), window=win)
    for c in SCHEMA.contours:
        for P, col, z in ((uv(gt[c.start:c.stop]), LABEL, 5), (uv(moved[c.start:c.stop]), MOVED, 6)):
            axs[3].plot(*P.T, "-o", color=col, lw=1.0, ms=2.2, mew=0, zorder=z)
    out = a.out or OUT / "figures" / f"warp_{a.ear}_{a.variant}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400)
    print(f"written {out}; largest vertex displacement {shift.max():.2f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
