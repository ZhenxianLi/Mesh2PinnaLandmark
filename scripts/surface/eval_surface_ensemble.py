"""Combine the out-of-fold predictions of several members into the out-of-fold surface line, fold-honestly.

    python scripts/surface/eval_surface_ensemble.py <member> [<member> ...] [--prior PATH] [--p 0 4 8 12 16]
        [--pooling contour landmark] [--resample none] [--source avg] [--out PATH] [--table PATH]

The weight of member m at landmark l is its family weight (every family counts equally) times the inverse p-th
power of its mean error at l; the points are combined by a weighted geometric median whose distances are
pooled over the blocks of SCHEMA (contour) or not (landmark). For the ears of fold k the errors, p and the
pooling are estimated inside folds.guard(k) on the out-of-fold predictions and labels of the other folds (p and
the pooling by leave-one-fold-out over them) and applied to fold k. The combined points are refined on the
surface with the resampling policy, its positions learned on the training folds for "learned". --prior adds
the stage-A prior as one more source. --table also fits the combination on all folds, the one used by the
model trained on all ears, and writes it for scripts/surface/bundle_surface.py.

Members are read from RUNS_DIR/surface/<member>/oof.npz (oof_last.npz with --source last), canonical frame.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import contours, earset, folds, io, metric, provenance
from pinna205.deep import registry
from pinna205.deep.data import fit_resampler
from pinna205.deep.ensemble import P_GRID, POOLINGS, PRIOR_SOURCE, cross_validated_combination, fit_combination
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA


def load_member(name: str, source: str) -> tuple[str, dict]:
    d = registry.member_dir(name)
    meta = json.loads((d / "member.json").read_text())
    z = io.load_preds(d / ("oof.npz" if source == "avg" else "oof_last.npz"))
    if np.any(z["fold"] < 0):
        raise SystemExit(f"{name}: predictions of a model trained on all ears are not out-of-fold")
    return meta["family"], dict(zip(z["names"], z["points"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("members", nargs="+")
    ap.add_argument("--prior", type=Path, default=None, help="stage-A prior (io.save_preds) as one more source")
    ap.add_argument("--p", type=float, nargs="+", default=list(P_GRID))
    ap.add_argument("--pooling", nargs="+", choices=POOLINGS, default=list(POOLINGS))
    ap.add_argument("--resample", choices=contours.POLICIES, default="none")
    ap.add_argument("--source", choices=["avg", "last"], default="avg")
    ap.add_argument("--out", type=Path, default=registry.RUNS / "ensemble" / "oof.npz")
    ap.add_argument("--table", type=Path, default=None, help="also write the combination fitted on all folds")
    a = ap.parse_args()

    sources, families, preds = [], [], []
    for name in a.members:
        fam, p = load_member(name, a.source)
        sources.append(name)
        families.append(fam)
        preds.append(p)
    if a.prior:
        z = io.load_preds(a.prior)
        sources.append(PRIOR_SOURCE)
        families.append(PRIOR_SOURCE)
        preds.append(dict(zip(z["names"], z["points"])))
    names = [e for e in folds.ears() if all(e in p for p in preds)]
    if len(names) < len(folds.ears()):
        print(f"note: {len(names)} of {len(folds.ears())} ears are covered by every source")
    S = np.stack([np.stack([p[n] for n in names]) for p in preds])           # (M, n, n_landmarks, 3)
    ears = EarSet(ears=names)
    by_name = {e.ear: e for e in ears}
    fold = np.array([folds.fold_of_ear(n) for n in names])

    combined, fitted = cross_validated_combination(S, names, sources, families, lambda e: by_name[e].landmarks,
                                                   a.p, a.pooling)
    out = np.empty_like(combined)
    for k in sorted(fitted):
        with folds.guard(k):
            resampler = fit_resampler(a.resample, [n for n, f in zip(names, fold) if f != k])
        for i in np.flatnonzero(fold == k):
            mesh = earset.CachedEar(names[i], earset.cache_path(names[i])).mesh     # one mesh at a time
            out[i] = contours.refine(combined[i], mesh, resampler)

    G = ears.landmarks()
    member_mm = {s: float(metric.ear_errors(S[m], G).mean()) for m, s in enumerate(sources)}
    for s, f, e in zip(sources, families, member_mm.values()):
        print(f"  {s:<24} {f:<10} {e:.4f} mm")
    summary = metric.summarize(out, G, names)
    per_fold = {int(k): float(metric.ear_errors(out[fold == k], G[fold == k]).mean()) for k in fitted}
    print(f"{len(names)} ears, {len(sources)} sources: combined {summary['mean_mm']:.4f} mm, 95 % interval "
          f"{summary['ci95_mm'][0]:.4f}-{summary['ci95_mm'][1]:.4f}; per fold "
          + "  ".join(f"{k}:{v:.4f}" for k, v in per_fold.items()))
    for k, c in fitted.items():
        print(f"  fold {k}: p {c.p:g}, pooling {c.pooling}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    io.save_preds(a.out, names, out, fold, sources=np.array(sources), families=np.array(families))
    doc = {"schema": SCHEMA.name, "sources": sources, "families": families, "source_files": a.source,
           "resample": a.resample, "p_grid": a.p, "poolings": a.pooling, "member_mm": member_mm,
           "summary": summary, "per_fold_mm": per_fold,
           "chosen": {int(k): {"p": c.p, "pooling": c.pooling,
                               "scores": {f"{p:g} {q}": v for (p, q), v in c.scores.items()}}
                      for k, c in fitted.items()},
           "code": provenance.code_version(), "time": provenance.now()}
    a.out.with_suffix(".json").write_text(json.dumps(doc, indent=1))
    print(f"written {a.out}")

    if a.table:
        c = fit_combination(S, G, fold, sources, families, a.p, a.pooling)
        a.table.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.table, sources=np.array(sources), families=np.array(families), weights=c.weights,
                            errors=c.errors, p=c.p, pooling=c.pooling, ears=len(names), schema=SCHEMA.name)
        print(f"combination fitted on all {len(names)} ears (p {c.p:g}, pooling {c.pooling}) -> {a.table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
