"""Annotation tool of the repeatability study of the labels.

    python tools/annotate.py select                                    # the study ears (deterministic)
    python tools/annotate.py prepare                                   # fine renders of the study ears, once
    python tools/annotate.py session --annotator NAME --session 1     # annotate; resumes where it stopped

The study ears are 16 ears of 16 different subjects, 8 left and 8 right, drawn with seed 0 from the included
subjects. Each ear is shown as the published depth image, hill-shaded, beside a shaded render of the mesh at
four times its resolution, both in the pixel coordinates of the published images (column, row; 1-based and
continuous, as in the published landmarks). A third panel shows the scheme on the mean shape of all labels, so
that the start, end and direction of every contour are clear; the labels of the ear itself are never shown.

The annotator traces the four contours in the order of the scheme, each from its first to its last point, by
clicking along it: left click adds a point, right click or backspace removes the last one, enter closes the
contour (at least two points), r restarts the open contour, b reopens the last closed one, s saves the ear once
all contours are closed, q quits. The toolbar zooms and pans. The raw clicks are saved, one JSON per ear; resampling them to the point counts of the scheme is left to the analysis.
The ears of a session come in an order drawn from the annotator's name and the session number.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from functools import lru_cache

import numpy as np

from pinna205 import fantini, folds
from pinna205.config import DATA_ROOT, DERIVED_DIR, RAW_DIR
from pinna205.provenance import code_version, now
from pinna205.schema import SCHEMA

ANN_DIR = DATA_ROOT / "annotation"
N_EARS, SEED, FINE = 16, 0, 4
COLOURS = ("tab:red", "tab:blue", "tab:green", "tab:purple")


def study_ears(seed: int = SEED, n: int = N_EARS) -> list[str]:
    """n ears of n different subjects, half left and half right."""
    subjects = folds.subjects()
    pick = np.random.default_rng(seed).choice(len(subjects), n, replace=False)
    return [f"{subjects[k]}_{'left' if j < n // 2 else 'right'}" for j, k in enumerate(pick)]


def session_order(ears: list[str], annotator: str, session: int) -> list[str]:
    seed = zlib.crc32(f"{annotator}/{session}".encode())
    return [ears[i] for i in np.random.default_rng(seed).permutation(len(ears))]


def image_index() -> dict[str, int]:
    """Ear -> position of its image in the published arrays."""
    rows = json.loads((DERIVED_DIR / "fantini" / "index_raw.json").read_text())
    return {f"{r['subject']}_{r['side']}": int(r["image"]) for r in rows}


@lru_cache(maxsize=1)
def _published() -> np.ndarray:
    import scipy.io as sio
    return sio.loadmat(RAW_DIR / "zenodo_12698286" / "pinna_images.mat")["pinna_images"]


def published_image(i: int) -> np.ndarray:
    return _published()[i].astype(float)


def fine_grid(factor: int = FINE) -> tuple[np.ndarray, np.ndarray]:
    """Columns and rows (1-based pixel units) of the centres of a grid `factor` times finer than the images."""
    cols = 0.5 + (np.arange(fantini.IMG_W * factor) + 0.5) / factor
    rows = 0.5 + (np.arange(fantini.IMG_H * factor) + 0.5) / factor
    return cols, rows


def render_fine(subject: str, side: str, factor: int = FINE) -> np.ndarray:
    """Depth (metres, NaN where nothing is hit) on the fine grid, from rays like those of the published images."""
    import trimesh
    mesh = trimesh.load(RAW_DIR / "hutubs" / "meshes" / f"{subject}.ply", process=False, force="mesh")
    C, R = np.meshgrid(*fine_grid(factor))
    P = fantini.lift(mesh, C.ravel(), R.ravel(), side)
    return np.abs(P[:, 1]).reshape(C.shape)


class Tracer:
    """Clicks of one ear, contour by contour in the order of the scheme."""

    def __init__(self, names=SCHEMA.names) -> None:
        self.names = tuple(names)
        self.closed: dict[str, list[list[float]]] = {}
        self.points: list[list[float]] = []

    @property
    def current(self) -> str | None:
        return self.names[len(self.closed)] if len(self.closed) < len(self.names) else None

    @property
    def complete(self) -> bool:
        return self.current is None

    def add(self, col: float, row: float) -> None:
        if not self.complete:
            self.points.append([float(col), float(row)])

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    def restart(self) -> None:
        self.points = []

    def reopen(self) -> None:
        """Make the last closed contour the open one again, with its points."""
        if self.closed and not self.points:
            self.points = self.closed.pop(self.names[len(self.closed) - 1])

    def close(self) -> bool:
        """Close the current contour; refused with fewer than two points."""
        if self.complete or len(self.points) < 2:
            return False
        self.closed[self.current] = self.points
        self.points = []
        return True


def ear_record(ear: str, image: int, annotator: str, session: int, tracer: Tracer, started: str) -> dict:
    return {"ear": ear, "image": image, "annotator": annotator, "session": session, "schema": SCHEMA.name,
            "coordinates": "pixels of the published depth images: column, row; 1-based, continuous",
            "started": started, "saved": now(), "code": code_version(), "contours": tracer.closed}


def read_session(annotator: str, session: int) -> dict[str, dict]:
    d = ANN_DIR / annotator / f"session{session}"
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}


def mean_scheme() -> np.ndarray:
    """Mean pixel positions of the published landmarks over the included ears (the orientation panel)."""
    z = np.load(DERIVED_DIR / "landmarks" / "all.npz")
    keep = [i for i, n in enumerate(z["names"]) if str(n) in set(folds.ears())]
    return z["pixel"][keep].mean(axis=0)


class Window:
    """Matplotlib front end of a Tracer for one ear."""

    def __init__(self, ear: str, depth: np.ndarray, fine: np.ndarray | None, scheme: np.ndarray) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LightSource

        self.ear, self.tracer, self.saved, self.quit = ear, Tracer(), False, False
        ls = LightSource(azdeg=315, altdeg=45)
        self.fig, axes = plt.subplots(1, 3, figsize=(16, 7), gridspec_kw={"width_ratios": [4, 4, 2]})
        extent = (0.5, fantini.IMG_W + 0.5, 0.5, fantini.IMG_H + 0.5)
        for ax, img, title in ((axes[0], depth, "published depth image"), (axes[1], fine, "mesh, 4x")):
            if img is None:
                ax.set_axis_off()
                continue
            z = np.where(np.isfinite(img) & (img > 0), img, np.nanmin(np.where(img > 0, img, np.nan)))
            step = (fantini.DU, fantini.DV) if img.shape == depth.shape else (fantini.DU / FINE, fantini.DV / FINE)
            ax.imshow(ls.hillshade(z, vert_exag=1.0, dx=step[0], dy=step[1]), cmap="gray", origin="lower",
                      extent=extent, interpolation="nearest")
            ax.set_title(title)
        self.draw_axes = axes[:2]
        for k, c in enumerate(SCHEMA.contours):
            axes[2].plot(*scheme[c.start:c.stop].T, color=COLOURS[k % len(COLOURS)], lw=1.5, label=c.name)
            axes[2].plot(*scheme[c.start], "o", color=COLOURS[k % len(COLOURS)])
        axes[2].set_aspect("equal")
        axes[2].set_title("scheme: dot = first point")
        axes[2].legend(fontsize=7, loc="lower right")
        for ax in self.draw_axes:
            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])
        self.artists = []
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.redraw()

    def on_click(self, event) -> None:
        if event.inaxes not in self.draw_axes or event.xdata is None:
            return
        if self.fig.canvas.toolbar is not None and getattr(self.fig.canvas.toolbar, "mode", ""):
            return                                   # zooming or panning
        if event.button == 1:
            self.tracer.add(event.xdata, event.ydata)
        elif event.button == 3:
            self.tracer.undo()
        self.redraw()

    def on_key(self, event) -> None:
        import matplotlib.pyplot as plt
        if event.key in ("enter", "return"):
            self.tracer.close()
        elif event.key == "backspace":
            self.tracer.undo()
        elif event.key == "r":
            self.tracer.restart()
        elif event.key == "b":
            self.tracer.reopen()
        elif event.key == "s" and self.tracer.complete:
            self.saved = True
            plt.close(self.fig)
            return
        elif event.key == "q":
            self.quit = True
            plt.close(self.fig)
            return
        self.redraw()

    def redraw(self) -> None:
        for a in self.artists:
            a.remove()
        self.artists = []
        for ax in self.draw_axes:
            for k, name in enumerate(self.tracer.names):
                pts = self.tracer.closed.get(name, self.tracer.points if name == self.tracer.current else [])
                if pts:
                    P = np.asarray(pts)
                    self.artists += ax.plot(P[:, 0], P[:, 1], ".-", color=COLOURS[k % len(COLOURS)], lw=1, ms=4)
        cur = self.tracer.current
        msg = (f"{self.ear}: trace {cur} ({len(self.tracer.points)} points); enter closes, right click undoes"
               if cur else f"{self.ear}: all contours closed; s saves, b reopens the last one, q quits")
        self.fig.suptitle(msg)
        self.fig.canvas.draw_idle()


def cmd_select(a) -> int:
    ears = study_ears()
    idx = image_index()
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    doc = {"rule": f"{N_EARS} subjects drawn with numpy default_rng({SEED}).choice from the included subjects "
                   f"sorted by number; the first half left ears, the second half right ears",
           "ears": ears, "images": [idx[e] for e in ears], "generated": now(), "code": code_version()}
    (ANN_DIR / "study.json").write_text(json.dumps(doc, indent=1))
    print("\n".join(ears))
    return 0


def cmd_prepare(a) -> int:
    out = ANN_DIR / "renders"
    out.mkdir(parents=True, exist_ok=True)
    for ear in study_ears():
        path = out / f"{ear}.npz"
        if not path.exists():
            subject, side = ear.rsplit("_", 1)
            np.savez_compressed(path, depth=render_fine(subject, side))
            print(f"{ear} rendered", flush=True)
    return 0


def cmd_session(a) -> int:
    import matplotlib.pyplot as plt
    out = ANN_DIR / a.annotator / f"session{a.session}"
    out.mkdir(parents=True, exist_ok=True)
    idx, scheme = image_index(), mean_scheme()
    todo = [e for e in session_order(study_ears(), a.annotator, a.session) if not (out / f"{e}.json").exists()]
    print(f"{len(todo)} ears left in this session")
    for ear in todo:
        render = ANN_DIR / "renders" / f"{ear}.npz"
        fine = np.load(render)["depth"] if render.exists() else None
        started = now()
        w = Window(ear, published_image(idx[ear]), fine, scheme)
        plt.show()
        if w.quit:
            print("stopped; the saved ears are kept")
            return 0
        if w.saved:
            (out / f"{ear}.json").write_text(json.dumps(
                ear_record(ear, idx[ear], a.annotator, a.session, w.tracer, started), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("prepare")
    s = sub.add_parser("session")
    s.add_argument("--annotator", required=True)
    s.add_argument("--session", type=int, required=True)
    a = ap.parse_args(argv)
    return {"select": cmd_select, "prepare": cmd_prepare, "session": cmd_session}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
