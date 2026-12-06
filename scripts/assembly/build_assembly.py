"""Fit the fusion of the delivered estimator on all folds and write MODEL_DIR/assembly.npz.

    python scripts/assembly/build_assembly.py --surface PATH --image PATH --repaired-prior PATH [--scalar]

The weight table is fitted on the out-of-fold predictions of all ears. The resampling policy is the one with
the lowest error over the five folds when each is fused with a table fitted on the other four
(pinna205.fusion.choose_policy); learned positions come from all labels. The threshold of the prior repair is
the one fitted on all ears by scripts/surface/repair_prior.py (tau_all of its output file).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from pinna205 import contours, folds, fusion, io, provenance
from pinna205.config import MODEL_DIR
from pinna205.earset import EarSet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--surface", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--repaired-prior", type=Path, required=True, help="output of scripts/surface/repair_prior.py")
    ap.add_argument("--scalar", action="store_true", help="the scalar control instead of the directional fusion")
    ap.add_argument("--out", type=Path, default=MODEL_DIR / "assembly.npz")
    a = ap.parse_args()

    zs, zi = io.load_preds(a.surface), io.load_preds(a.image)
    surf, img = dict(zip(zs["names"], zs["points"])), dict(zip(zi["names"], zi["points"]))
    names = folds.ears()
    missing = [e for e in names if e not in surf or e not in img]
    if missing:
        raise SystemExit(f"{len(missing)} ears lack a prediction of one of the lines (first {missing[0]})")
    S, I = np.stack([surf[e] for e in names]), np.stack([img[e] for e in names])
    es = EarSet()
    G = es.landmarks()
    meshes: dict = {}

    def mesh(e):
        if e not in meshes:
            meshes[e] = es[es.index(e)].mesh
        return meshes[e]

    table = fusion.fit(S, I, G, scalar=a.scalar)
    policy, scores = fusion.choose_policy(S, I, names, lambda e: es[es.index(e)].landmarks, mesh,
                                          list(range(folds.n_folds())), scalar=a.scalar)
    resampler = contours.Resampler.fit(policy, G)
    tau = float(io.load_preds(a.repaired_prior)["tau_all"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **table.to_arrays(), **resampler.to_arrays(), repair_tau=tau,
                        repair_unit=str(io.load_preds(a.repaired_prior)["unit"]),
                        inputs=np.array([str(a.surface), str(a.image), str(a.repaired_prior)]),
                        code=provenance.code_version())
    print(f"{len(names)} ears: mean w_t {table.wt.mean():.2f}, mean w_b {table.wb.mean():.2f}, policy {policy} "
          f"({', '.join(f'{p} {v:.4f}' for p, v in scores.items())}), repair tau {tau:.3f} mm -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
