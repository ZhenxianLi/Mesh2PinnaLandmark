"""Render the view caches of the image line.

    python scripts/image/build_views.py [--groups g1,g2] [--workers N] [--ears e1,e2 | --limit N] [--force]
    python scripts/image/build_views.py --canonical [--sets final,0,1] [--groups ...] [...]

Without --canonical, the views of the crop-pose groups of configs/image_groups.json are rendered with every ear
as it lies in the canonical frame of the ear cache (views/crop/<view>.npz). With --canonical, the views of the
canonical-pose groups are rendered under every pose set of RUNS_DIR/image/canonical/transforms.npz
(scripts/image/canonical_pose.py): one per held-out fold and one for the model trained on all ears
(views/canonical_f<k>/ and views/canonical_final/). The frame of a view follows from the crop box alone.
--limit keeps the first N ears (smoke runs).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pinna205 import earset, folds
from pinna205.image import render
from pinna205.image.train import TRANSFORMS_FILE, load_groups
from pinna205.shape import Rigid


def render_one(job) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ear, view, frame, centre, transform, spp = job
    t0 = time.time()
    mesh = render.posed(earset.CachedEar(ear, earset.cache_path(ear)).mesh, transform)
    d, n, m = render.render(mesh, frame, view.R(), centre, spp)
    return d, n.astype(np.float16), m, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--canonical", action="store_true", help="render the canonical-pose groups")
    ap.add_argument("--groups", default="", help="comma list of groups (default: every group of the pose)")
    ap.add_argument("--sets", default="", help="canonical pose sets to render: final and/or fold numbers")
    ap.add_argument("--ears", default="", help="comma list of ears (default: every ear of the folds)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--views-dir", default=None, help=f"default {render.VIEW_DIR}")
    a = ap.parse_args()

    doc = load_groups()
    pose = "canonical" if a.canonical else "crop"
    names = a.groups.split(",") if a.groups else [g for g, s in doc["groups"].items() if s["pose"] == pose]
    views = []
    for g in names:
        if doc["groups"][g]["pose"] != pose:
            raise SystemExit(f"{g} is not a {pose}-pose group")
        v = render.View(*(float(x) for x in doc["groups"][g]["view"]))
        if v not in views:
            views.append(v)
    px, spp = float(doc["render"]["px"]), float(doc["render"]["samples_per_px"])
    ears = a.ears.split(",") if a.ears else folds.ears()
    ears = ears[:a.limit] if a.limit else ears

    if pose == "crop":
        sets = {"crop": (None, [None] * len(ears))}
    else:
        z = np.load(TRANSFORMS_FILE)
        tnames = [str(n) for n in z["names"]]
        missing = [e for e in ears if e not in tnames]
        if missing:
            raise SystemExit(f"{len(missing)} ears have no canonical transform (first {missing[0]})")
        rows = [tnames.index(e) for e in ears]
        wanted = a.sets.split(",") if a.sets else None
        sets = {}
        for s, set_name in enumerate(str(x) for x in z["sets"]):
            key = "final" if set_name == render.pose_set("canonical") else set_name.rsplit("_f", 1)[1]
            if wanted is not None and key not in wanted:
                continue
            sets[set_name] = (z["reference"][s], [Rigid(z["rotation"][s, i], z["translation"][s, i],
                                                        float(z["scale"][s, i])) for i in rows])

    print(f"{len(ears)} ears, views {[v.tag for v in views]}, pose sets {list(sets)}, px {px}", flush=True)
    t_all, times = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for set_name, (reference, transforms) in sets.items():
            for view in views:
                path = render.cache_path(set_name, view, a.views_dir)
                T = [t or Rigid(np.eye(3), np.zeros(3)) for t in transforms]
                if path.exists() and not a.force:
                    # a cache is reused only when it holds these ears in these poses: one written for a subset
                    # (a smoke run) or under other transforms is rendered again
                    with np.load(path) as z:
                        held = [str(n) for n in z["names"]]
                        same = held == list(ears) and np.allclose(z["rotation"], [t.rotation for t in T])
                    if same:
                        print(f"  {path} exists, skipped", flush=True)
                        continue
                    print(f"  {path} holds {len(held)} ears or other poses than asked for; rendered again",
                          flush=True)
                frame, centre = render.view_frame(view, px)
                jobs = [(e, view, frame, centre, t, spp) for e, t in zip(ears, transforms)]
                out = list(pool.map(render_one, jobs))
                times += [o[3] for o in out]
                render.ViewCache(names=list(ears), depth=np.stack([o[0] for o in out]),
                                 normal=np.stack([o[1] for o in out]), mask=np.stack([o[2] for o in out]),
                                 frame=frame, view=view, centre=centre, pose=set_name,
                                 scale=np.array([t.scale for t in T], float),
                                 rotation=np.stack([t.rotation for t in T]),
                                 translation=np.stack([t.translation for t in T]),
                                 reference=np.zeros((0, 3)) if reference is None else reference,
                                 samples_per_px=spp).save(path)
                size = path.stat().st_size
                print(f"  {path}: {frame.H}x{frame.W} px, {size / len(ears) / 1e3:.0f} kB per ear", flush=True)
    if times:
        print(f"{len(times)} renders in {time.time() - t_all:.1f} s; per render (one process): median "
              f"{np.median(times):.2f} s, max {max(times):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
