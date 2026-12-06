"""Assemble the image-line bundle from the models trained on all ears and the combiners.

    python scripts/image/build_bundle.py [--first first] [--final all] [--out DIR]

Takes the final combiner (RUNS_DIR/image/combined/<final>/combiner.npz), the first-stage combiner
(.../<first>/combiner.npz) and RUNS_DIR/image/<group>/final.pt of every group of the final combiner, and writes
MODEL_DIR/image (or --out). The bundle records the schema name; ImageLine refuses a bundle of another schema.
It is an inference bundle: networks, shape models and weight tables are all estimated from all ears.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from pinna205.image.combine import Combiner
from pinna205.image.image_line import BUNDLE_DIR, build_bundle
from pinna205.image.train import RUNS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", default="first", help="first-stage combination; empty without canonical groups")
    ap.add_argument("--final", default="all", help="combination of all groups")
    ap.add_argument("--out", default=str(BUNDLE_DIR))
    a = ap.parse_args()

    def load(name: str) -> Combiner:
        return Combiner.from_arrays(dict(np.load(RUNS / "combined" / name / "combiner.npz")))

    final = load(a.final)
    first = load(a.first) if a.first else None
    checkpoints = {g: RUNS / g / "final.pt" for g in final.groups}
    missing = [g for g, p in checkpoints.items() if not p.exists()]
    if missing:
        raise SystemExit(f"no model trained on all ears for {missing}; run train_group.py --final")
    out = build_bundle(a.out, checkpoints, final, first)
    print(f"bundle of {len(final.groups)} groups written to {out} (first stage: "
          f"{list(first.groups) if first else 'none'}; K {final.K}, lam {final.lam:g}, wpow {final.wpow:g}, "
          f"resampling {final.resampler.policy})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
