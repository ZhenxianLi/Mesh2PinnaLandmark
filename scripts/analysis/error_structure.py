"""Structure of the error (Fig. 3 of the paper): where on the pinna the systems err, and in which direction.

    python scripts/analysis/error_structure.py [--out RUNS_DIR/analysis/error_structure.json]

For stage A, the surface line, the image line, the fused estimator and the two learned baselines: the mean
error of every landmark over the ears, split along and across the true contour; per contour the mean, along,
across and the share of the squared error along the contour; the error at the contour ends (the anatomical
anchors) against the interior points; the ten worst landmarks; the distribution over subjects. Also the mean
label shape in the canonical frame (the backdrop of the figure) and the correlation of the per-ear errors
between systems. Reads RUNS_DIR; labels come from the ear cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pinna205 import metric, report
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

SYSTEMS = {"stage_a": "stage_a/default/oof_chosen.npz", "surface": "surface/ensemble/oof_none.npz",
           "image": "image/combined/adopted/oof.npz", "fused": "assembly/oof.npz",
           "asm": "baselines/asm/default/oof.npz", "pointnet": "baselines/pointnet/default/oof.npz"}
N_WORST = 10


def landmark_rows(X, G) -> list[dict]:
    d = metric.distances(X, G).mean(axis=0)
    along, across = (v.mean(axis=0) for v in metric.along_across(X, G))
    ids = SCHEMA.contour_ids()
    rows = []
    for i in range(SCHEMA.n_landmarks):
        c = SCHEMA.contours[ids[i]]
        rows.append({"landmark": i, "contour": c.name, "position": i - c.start, "size": c.size,
                     "anchor": i in c.anchors, "mean_mm": float(d[i]), "along_mm": float(along[i]),
                     "across_mm": float(across[i])})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "error_structure.json")
    a = ap.parse_args()

    es = EarSet()
    names, G = list(es.names), es.landmarks()
    inputs = {k: RUNS_DIR / v for k, v in SYSTEMS.items()}
    anchors = set(SCHEMA.anchors.tolist())
    systems, ear_err = {}, {}
    for key, path in inputs.items():
        X = report.load_oof(path, names)
        s = report.system_stats(X, G, names)
        rows = landmark_rows(X, G)
        d = np.array([r["mean_mm"] for r in rows])
        anchor_idx = np.array(sorted(anchors))
        interior = np.array([i for i in range(SCHEMA.n_landmarks) if i not in anchors])
        worst = sorted(rows, key=lambda r: -r["mean_mm"])[:N_WORST]
        e = metric.ear_errors(X, G)
        _, subj = metric.subject_means(e, names)
        ear_err[key] = e
        systems[key] = {
            "mean_mm": s["mean_mm"], "ci95_mm": s["ci95_mm"], "along_mm": s["along_mm"], "across_mm": s["across_mm"],
            "along_share_of_squared_error": s["along_share_of_squared_error"], "contours": s["contours"],
            "anchors_mean_mm": float(d[anchor_idx].mean()), "interior_mean_mm": float(d[interior].mean()),
            "per_landmark_mm": s["per_landmark_mm"], "per_landmark_along_mm": s["per_landmark_along_mm"],
            "per_landmark_across_mm": s["per_landmark_across_mm"],
            "landmark_quantiles_mm": {q: float(np.percentile(d, int(q))) for q in ("10", "50", "90")},
            "worst_landmarks": worst,
            "subjects": {"quartiles_mm": s["subject_quartiles_mm"], "p90_mm": float(np.percentile(subj, 90)),
                         "worst_mm": float(subj.max()), "worst": s["worst_subject"],
                         "best_mm": float(subj.min())},
            "ears": {"p90_mm": float(np.percentile(e, 90)), "worst_mm": float(e.max()),
                     "worst": names[int(np.argmax(e))], "best_mm": float(e.min()), "best": names[int(np.argmin(e))]}}
        print(f"  {key:<10} {s['mean_mm']:.4f} mm  along {s['along_mm']:.3f} across {s['across_mm']:.3f} "
              f"share {100 * s['along_share_of_squared_error']:.1f} %  anchors {systems[key]['anchors_mean_mm']:.3f} "
              f"interior {systems[key]['interior_mean_mm']:.3f}; worst landmark {worst[0]['landmark']} "
              f"({worst[0]['contour']}) {worst[0]['mean_mm']:.3f} mm", flush=True)
    keys = list(systems)
    corr = {f"{p}_vs_{q}": float(np.corrcoef(ear_err[p], ear_err[q])[0, 1])
            for i, p in enumerate(keys) for q in keys[i + 1:]}
    subj_corr = {f"{p}_vs_{q}": float(np.corrcoef(metric.subject_means(ear_err[p], names)[1],
                                                  metric.subject_means(ear_err[q], names)[1])[0, 1])
                 for i, p in enumerate(keys) for q in keys[i + 1:]}
    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "ears": len(names),
           "contours": [{"name": c.name, "start": c.start, "stop": c.stop, "anchors": list(c.anchors)}
                        for c in SCHEMA.contours],
           "mean_label_shape_mm": G.mean(axis=0).tolist(), "systems": systems,
           "ear_error_correlation": corr, "subject_error_correlation": subj_corr,
           "provenance": report.provenance_record("scripts/analysis/error_structure.py", inputs)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
