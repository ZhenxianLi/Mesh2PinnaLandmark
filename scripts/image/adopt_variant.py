"""Decide between the image line and a registered alternative of it by the adoption rule of the registry.

    python scripts/image/adopt_variant.py --alt cutout02 --alt-runs RUNS_DIR/variants/cutout02 [--name all]

Both recipes are trained and combined fold-honestly; their out-of-fold combinations (combined/<name>/oof.npz,
no resampling) are compared paired on subjects (pinna205.metric.paired). As experiments/REGISTRY.md requires,
the alternative is adopted only if at least four of the five folds improve and the 90 % subject-bootstrap
interval of the paired difference excludes zero; otherwise the base recipe stays. The files of the adopted
combination are copied to RUNS_DIR/image/combined/adopted/, the input of the prior repair and of the fusion,
and RUNS_DIR/image/adopted.json, written last, records the decision.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, io, metric, provenance
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet

ADOPTED = RUNS_DIR / "image" / "adopted.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alt", required=True, help="name of the registered alternative")
    ap.add_argument("--alt-runs", type=Path, required=True, help="runs directory of the alternative")
    ap.add_argument("--name", default="all", help="the combination compared (scripts/image/combine.py NAME)")
    a = ap.parse_args()
    dirs = {"base": RUNS_DIR / "image" / "combined" / a.name, a.alt: a.alt_runs / "image" / "combined" / a.name}
    preds = {k: io.load_preds(d / "oof.npz") for k, d in dirs.items()}
    names = folds.ears()
    by_name = {k: dict(zip(z["names"], z["points"])) for k, z in preds.items()}
    missing = [e for e in names for k in by_name if e not in by_name[k]]
    if missing:
        raise SystemExit(f"{len(missing)} ears lack a prediction (first {missing[0]}); both recipes need all folds")
    G = EarSet().landmarks()
    err = {k: metric.ear_errors(np.stack([p[e] for e in names]), G) for k, p in by_name.items()}
    p = metric.paired(err["base"], err[a.alt], names)
    chosen = a.alt if p["adopt"] else "base"
    dest = RUNS_DIR / "image" / "combined" / "adopted"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(dirs[chosen], dest)
    doc = {"adopted": chosen, "alternative": a.alt, "combination": a.name,
           "runs": str(a.alt_runs if chosen == a.alt else RUNS_DIR),
           "rule": "adopted if at least 4 of 5 folds improve and the 90 % subject-bootstrap interval of the "
                   "paired difference (alternative minus base) excludes zero",
           "paired_alternative_minus_base": p,
           "mean_mm": {k: float(v.mean()) for k, v in err.items()},
           "inputs": {k: str(d / "oof.npz") for k, d in dirs.items()},
           "input_sha256": {k: provenance.file_hash(d / "oof.npz") for k, d in dirs.items()},
           "code": provenance.code_version(), "time": provenance.now()}
    ADOPTED.parent.mkdir(parents=True, exist_ok=True)
    ADOPTED.write_text(json.dumps(doc, indent=1))
    print(f"base {doc['mean_mm']['base']:.4f} mm, {a.alt} {doc['mean_mm'][a.alt]:.4f} mm; paired difference "
          f"{p['mean_diff_mm']:+.4f} mm, 90 % interval [{p['ci90_mm'][0]:+.4f}, {p['ci90_mm'][1]:+.4f}], "
          f"{p['folds_improved']}/{p['folds']} folds improve -> adopted: {chosen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
