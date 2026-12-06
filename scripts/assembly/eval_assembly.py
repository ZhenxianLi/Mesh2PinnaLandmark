"""Fuse the out-of-fold predictions of the surface line and the image line, fold-honestly.

    python scripts/assembly/eval_assembly.py --surface PATH --image PATH [--out-dir DIR]

Both inputs are out-of-fold io.save_preds files in the canonical frame (scripts/surface/eval_surface_ensemble.py
and scripts/image/combine.py). The directional fusion and its scalar control are both run with
pinna205.fusion.out_of_fold: for every fold the weight table and the resampling policy come from the other
folds only. Writes in RUNS_DIR/assembly/ (or --out-dir): oof.npz (directional), oof_scalar.npz, and
assembly.json with the summaries of both lines and both fusions, comparisons paired on subjects (directional
against the scalar control and against each line) and, per fold, the mean weights and the chosen policy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, fusion, io, metric, provenance
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--surface", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=RUNS_DIR / "assembly")
    a = ap.parse_args()

    zs, zi = io.load_preds(a.surface), io.load_preds(a.image)
    surf, img = dict(zip(zs["names"], zs["points"])), dict(zip(zi["names"], zi["points"]))
    names = [e for e in folds.ears() if e in surf and e in img]
    if len(names) < len(folds.ears()):
        print(f"note: {len(names)} of {len(folds.ears())} ears are covered by both lines")
    S, I = np.stack([surf[e] for e in names]), np.stack([img[e] for e in names])
    es = EarSet(ears=names)
    meshes: dict = {}

    def label(e):
        return es[es.index(e)].landmarks

    def mesh(e):
        if e not in meshes:
            meshes[e] = es[es.index(e)].mesh
        return meshes[e]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for mode, scalar in (("directional", False), ("scalar", True)):
        X, report = fusion.out_of_fold(S, I, names, label, mesh, scalar=scalar)
        runs[mode] = (X, report)
        io.save_preds(a.out_dir / ("oof.npz" if mode == "directional" else "oof_scalar.npz"), names, X,
                      [folds.fold_of_ear(e) for e in names])
        for k, r in report.items():
            print(f"  [{mode}] fold {k}: mean w_t {r['table'].wt.mean():.2f}, mean w_b {r['table'].wb.mean():.2f}, "
                  f"policy {r['policy']}")

    G = es.landmarks()
    err = {"surface": metric.ear_errors(S, G), "image": metric.ear_errors(I, G),
           "scalar": metric.ear_errors(runs["scalar"][0], G), "directional": metric.ear_errors(runs["directional"][0], G)}
    summary = {"surface": metric.summarize(S, G, names), "image": metric.summarize(I, G, names),
               "scalar": metric.summarize(runs["scalar"][0], G, names),
               "directional": metric.summarize(runs["directional"][0], G, names)}
    paired = {"directional_vs_scalar": metric.paired(err["scalar"], err["directional"], names),
              "directional_vs_surface": metric.paired(err["surface"], err["directional"], names),
              "directional_vs_image": metric.paired(err["image"], err["directional"], names)}
    for k, v in summary.items():
        print(f"{k:<12} {v['mean_mm']:.4f} mm  [{v['ci95_mm'][0]:.4f}, {v['ci95_mm'][1]:.4f}]")
    for k, v in paired.items():
        print(f"{k:<24} {v['mean_diff_mm']:+.4f} mm  90 % [{v['ci90_mm'][0]:+.4f}, {v['ci90_mm'][1]:+.4f}]  "
              f"{v['subjects_improved']}/{v['subjects']} subjects, {v['folds_improved']}/{v['folds']} folds")
    doc = {"schema": SCHEMA.name, "inputs": {"surface": str(a.surface), "image": str(a.image)},
           "input_sha256": {"surface": provenance.file_hash(a.surface), "image": provenance.file_hash(a.image)},
           "ears": names, "per_ear_mm": {k: v.tolist() for k, v in err.items()}, "summary": summary,
           "paired": paired,
           "folds": {mode: {int(k): {"wt": r["table"].wt.tolist(), "wb": r["table"].wb.tolist(),
                                     "policy": r["policy"], "policy_scores": r["policy_scores"]}
                            for k, r in runs[mode][1].items()} for mode in runs},
           "code": provenance.code_version(), "time": provenance.now()}
    (a.out_dir / "assembly.json").write_text(json.dumps(doc, indent=1))
    print(f"written {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
