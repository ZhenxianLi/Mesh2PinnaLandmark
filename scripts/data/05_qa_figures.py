"""One quality-check figure per ear, and contact sheets for a quick review.

    python scripts/data/05_qa_figures.py [--ears pp03_left,pp10_right]

Panels: (a) the published depth image with the published 2D landmarks; (b) the mesh seen from the side of the
ear, shaded, with the lifted 3D landmarks; (c) the depth of every label along the four contours, with the first
intersection of the viewing ray dotted and the labels that moved more than 1 mm when lifted circled. Writes
derived/qa/<ear>.png and derived/qa/sheet_<k>.png.
"""
from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from PIL import Image  # noqa: E402

from pinna205 import fantini  # noqa: E402
from pinna205.config import DERIVED_DIR, RAW_DIR  # noqa: E402
from pinna205.schema import SCHEMA  # noqa: E402

COLOURS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd")


def shaded_side_view(ax, mesh, side):
    s = fantini.side_sign(side)
    V = mesh.vertices * 1000.0
    F = mesh.faces
    c = V[F].mean(1)
    keep = (c[:, 0] > -40) & (c[:, 0] < 30) & (c[:, 2] > -37.5) & (c[:, 2] < 42.5) & (s * c[:, 1] > 20)
    tri = V[F[keep]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([0.3, s * 1.0, 0.5])
    light /= np.linalg.norm(light)
    shade = 0.3 + 0.7 * np.clip(np.abs(n @ light), 0, 1)
    order = np.argsort(s * tri.mean(1)[:, 1])            # far faces first
    polys = np.stack([-tri[order][:, :, 0], tri[order][:, :, 2]], -1)
    rgb = np.c_[shade[order] * 0.92, shade[order] * 0.82, shade[order] * 0.74]
    ax.add_collection(PolyCollection(polys, facecolors=rgb, edgecolors="none", rasterized=True))
    ax.set_xlim(-30, 40)
    ax.set_ylim(-37.5, 42.5)
    ax.set_aspect("equal")


def figure(name, img, L2, P, pub, ray, residual, mesh, side, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    ax[0].imshow(np.where(img > 0, img * 1000, np.nan), origin="lower", cmap="gray",
                 extent=(0.5, fantini.IMG_W + 0.5, 0.5, fantini.IMG_H + 0.5))
    shaded_side_view(ax[1], mesh, side)
    for k, c in enumerate(SCHEMA.contours):
        sl = slice(c.start, c.stop)
        idx = np.arange(c.start, c.stop)
        ax[0].plot(L2[sl, 0], L2[sl, 1], ".", ms=3, color=COLOURS[k])
        ax[1].plot(-P[sl, 0], P[sl, 2], ".", ms=3, color=COLOURS[k])
        ax[2].plot(idx, ray[sl], ":", color="0.55", lw=1)
        ax[2].plot(idx, np.abs(P[sl, 1]), "-", color=COLOURS[k], lw=1.2, label=c.name)
    far = np.flatnonzero(residual > 1.0)
    ax[2].plot(far, np.abs(P[far, 1]), "o", mfc="none", mec="k", ms=6, label="moved > 1 mm")
    ax[0].set_title(f"{name}: published image, 2D landmarks", fontsize=9)
    ax[1].set_title("mesh from the side, 3D labels (mm)", fontsize=9)
    ax[2].set_title(f"depth |y| of the labels (dotted: first ray hit); max move {residual.max():.2f} mm",
                    fontsize=9)
    ax[2].set_xlabel("landmark index")
    ax[2].set_ylabel("mm")
    ax[2].legend(fontsize=7, loc="best")
    for a in ax[:2]:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def contact_sheets(paths, out_dir, per_sheet=12, cols=3):
    sheets = []
    for s in range(0, len(paths), per_sheet):
        ims = [Image.open(p).convert("RGB") for p in paths[s:s + per_sheet]]
        w, h = ims[0].size
        rows = (len(ims) + cols - 1) // cols
        sheet = Image.new("RGB", (w * cols, h * rows), "white")
        for i, im in enumerate(ims):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet = sheet.resize((sheet.width // 2, sheet.height // 2))
        p = out_dir / f"sheet_{s // per_sheet:02d}.png"
        sheet.save(p)
        sheets.append(p)
    return sheets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ears", default="")
    a = ap.parse_args()
    lm = np.load(DERIVED_DIR / "landmarks" / "all.npz")
    names = [str(n) for n in lm["names"]]
    images = sio.loadmat(RAW_DIR / "zenodo_12698286" / "pinna_images.mat")["pinna_images"]
    out = DERIVED_DIR / "qa"
    out.mkdir(parents=True, exist_ok=True)
    wanted = a.ears.split(",") if a.ears else names
    paths, mesh, current = [], None, None
    for i, name in enumerate(names):
        if name not in wanted:
            continue
        subject, side = name.rsplit("_", 1)
        if subject != current:
            mesh, current = trimesh.load(RAW_DIR / "hutubs" / "meshes" / f"{subject}.ply", process=False), subject
        p = out / f"{name}.png"
        figure(name, images[i], lm["pixel"][i], lm["points"][i], np.abs(lm["published"][i][:, 1]),
               lm["ray_depth_mm"][i], lm["residual_mm"][i], mesh, side, p)
        paths.append(p)
    if not a.ears:
        sheets = contact_sheets(paths, out)
        print(f"{len(paths)} figures and {len(sheets)} contact sheets in {out}")
    else:
        print(f"{len(paths)} figures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
