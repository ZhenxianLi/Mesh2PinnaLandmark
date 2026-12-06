"""Frontal median-plane maps (elevation x frequency) of the study ears.

    python scripts/acoustic/map_figure.py [--ears EAR ...] [--variant full] [--out PATH]

Rows: the HUTUBS measurement, the HUTUBS simulation, the base mesh, the mesh warped by the out-of-fold error
(--variant, default full) and the difference warped minus base. One column per ear, ordered by landmark error;
by default five of the study ears spread over the error range (study_ears.json). Each map is shown relative to
its median level and interpolated linearly in elevation between the directions of its grid. Writes
RUNS_DIR/acoustic/figures/maps_<variant>.png (or --out).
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

from pinna205.acoustic import results  # noqa: E402
from pinna205.config import RUNS_DIR  # noqa: E402

OUT = RUNS_DIR / "acoustic"
FINE = np.arange(-45.0, 90.0 + 0.5, 1.0)


def default_ears(n: int = 5) -> list[str]:
    ears = sorted(json.loads((OUT / "study_ears.json").read_text())["ears"], key=lambda r: r["error_mm"])
    pick = np.unique(np.round(np.linspace(0, len(ears) - 1, min(n, len(ears)))).astype(int))
    return [ears[i]["ear"] for i in pick]


def median_plane(res, level, positions=None):
    """(elevations, levels (elevations, frequencies)) of the median-plane directions among `positions`."""
    pos = np.arange(len(res.grid)) if positions is None else np.asarray(positions)
    where = {p: i for i, p in enumerate(pos)}
    mp = [p for p in res.grid.median_plane() if p in where]
    return res.grid.elevation[mp], np.asarray(level)[[where[p] for p in mp]]


def on_fine(el, L):
    return np.stack([np.interp(FINE, el, L[:, j], left=np.nan, right=np.nan) for j in range(L.shape[1])], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ears", nargs="+", default=None)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = results.load()
    errors = {r["ear"]: r["error_mm"] for r in json.loads((OUT / "study_ears.json").read_text())["ears"]}
    ears = sorted(a.ears or default_ears(), key=lambda e: errors.get(e, np.inf))
    f = res.freqs / 1e3
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.5})
    fig, axs = plt.subplots(5, len(ears), figsize=(7.0, 5.0), squeeze=False, sharex=True, sharey=True)
    labels = ("measured", "HUTUBS simulation", "base mesh", a.variant, f"{a.variant} $-$ base")
    images = {}
    for c, ear in enumerate(ears):
        subject, side = ear.rsplit("_", 1)
        maps = []
        for kind in ("measured", "simulated"):
            pos, L = results.hutubs_level(subject, side, kind, res.freqs, res.grid)
            el, Lm = median_plane(res, L, pos)
            maps.append(on_fine(el, Lm - np.median(Lm)))
        el, B = median_plane(res, res.level(ear, "base"))
        _, W = median_plane(res, res.level(ear, a.variant))
        off = np.median(B)
        maps += [on_fine(el, B - off), on_fine(el, W - off), on_fine(el, W - B)]
        for r, Z in enumerate(maps):
            ax = axs[r, c]
            diff = r == 4
            kw = dict(cmap="RdBu_r", vmin=-6, vmax=6) if diff else dict(cmap="viridis", vmin=-25, vmax=10)
            images[diff] = ax.pcolormesh(f, FINE, Z, shading="gouraud", rasterized=True, **kw)
            ax.set_xticks([4, 8, 12])
            ax.set_yticks([-45, 0, 45, 90])
            ax.tick_params(length=2, pad=1.5)
            if c == 0:
                ax.set_ylabel(labels[r], labelpad=1, fontsize=7)
            if r == 0:
                ax.set_title(f"{ear.replace('_', ', ')}\n{errors.get(ear, np.nan):.2f} mm", fontsize=8, pad=3)
            if r == 4:
                ax.set_xlabel("frequency (kHz)", labelpad=1)
    fig.subplots_adjust(left=0.11, right=0.9, top=0.92, bottom=0.08, wspace=0.07, hspace=0.12)
    fig.text(0.005, 0.5, "elevation (deg)", rotation=90, va="center", ha="left")
    for diff, rows, lab in ((False, (0, 3), "level (dB)"), (True, (4, 4), "difference (dB)")):
        top, bottom = axs[rows[0], -1].get_position(), axs[rows[1], -1].get_position()
        cax = fig.add_axes([top.x1 + 0.012, bottom.y0, 0.012, top.y1 - bottom.y0])
        cb = fig.colorbar(images[diff], cax=cax)
        cb.set_label(lab, labelpad=2)
        cb.ax.tick_params(length=2, pad=1.5)
    out = a.out or OUT / "figures" / f"maps_{a.variant}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400)
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
