"""Combine view groups of the image line: out-of-fold predictions whose settings are chosen inside the training
folds, and the combiner of the model trained on all ears.

    python scripts/image/combine.py NAME --resample {none,uniform,learned} [--groups g1 g2 ... | --first-stage]
                                    [--pool point|block] [--ears e1,e2 | --limit N]

Reads RUNS_DIR/image/<group>/oof_f<k>.npz of every group (default: every group of configs/image_groups.json;
--first-stage: the crop-pose groups listed there for the first stage) and keeps the ears predicted by all of
them. pinna205.image.combine.cross_validate chooses K, lam and wpow inside the training folds of every held-out
fold, under folds.guard; fit_final chooses them over all folds and fits the combiner of the delivered model.
Writes RUNS_DIR/image/combined/NAME/: oof.npz (pinna205.io.save_preds, canonical frame), combiner.npz and
results.json (settings chosen per fold, scores of the candidates, statistics of the out-of-fold error).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from pinna205 import folds, io, metric
from pinna205.contours import POLICIES
from pinna205.earset import EarSet
from pinna205.image import combine
from pinna205.image.train import RUNS, load_groups


def load_group_oof(name: str) -> dict[str, np.ndarray]:
    """{ear: prediction} of one group, merged over its per-fold files."""
    files = sorted((RUNS / name).glob("oof_f*.npz"))
    if not files:
        raise SystemExit(f"no out-of-fold predictions of {name} in {RUNS / name}")
    out = {}
    for f in files:
        d = io.load_preds(f)
        out.update(zip(d["names"], d["points"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name")
    ap.add_argument("--resample", required=True, choices=POLICIES)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--first-stage", action="store_true")
    ap.add_argument("--pool", default=None, choices=combine.POOLS)
    ap.add_argument("--ears", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    doc = load_groups()
    cfg = doc["combine"]
    groups = (cfg["first_stage"] if a.first_stage else a.groups) or list(doc["groups"])
    grid = {k: tuple(v) for k, v in cfg["grid"].items()}
    pool = a.pool or cfg["pool"]
    oof = {g: load_group_oof(g) for g in groups}
    ears = [e for e in (a.ears.split(",") if a.ears else folds.ears()) if all(e in oof[g] for g in groups)]
    ears = ears[:a.limit] if a.limit else ears
    if not ears:
        raise SystemExit("no ear is predicted by every group")
    preds = np.stack([np.stack([oof[g][e] for e in ears]) for g in groups])            # (G, N, n, 3)
    es = EarSet(ears=ears)

    def label_of(ear: str) -> np.ndarray:
        return es[es.index(ear)].landmarks          # reported to the fold guard

    def mesh_of(ear: str):
        return es[es.index(ear)].mesh

    out_dir = RUNS / "combined" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(groups)} groups, {len(ears)} ears, resampling {a.resample}, pool {pool}", flush=True)

    t0 = time.time()
    combined, report = combine.cross_validate(groups, preds, ears, label_of, mesh_of, a.resample, grid,
                                              cfg["ssm_weight"], pool)
    io.save_preds(out_dir / "oof.npz", ears, combined, fold=[folds.fold_of_ear(e) for e in ears])
    final, final_report = combine.fit_final(groups, preds, ears, label_of, mesh_of, a.resample, grid,
                                            cfg["ssm_weight"], pool)
    np.savez(out_dir / "combiner.npz", **final.to_arrays())

    labels = es.landmarks()                     # every label, for scoring only, after all choices are made
    single = {g: float(metric.ear_errors(preds[i], labels).mean()) for i, g in enumerate(groups)}
    results = {"groups": groups, "ears": len(ears), "resample": a.resample, "pool": pool, "grid": cfg["grid"],
               "ssm_weight": cfg["ssm_weight"], "folds": {str(k): v for k, v in report.items()},
               "final": final_report, "group_error_before_combination_mm": single,
               "summary": metric.summarize(combined, labels, ears),
               "minutes": round((time.time() - t0) / 60, 2)}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(f"out-of-fold error {results['summary']['mean_mm']:.4f} mm over {len(ears)} ears; delivered settings "
          f"{final_report['chosen']}; written {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
