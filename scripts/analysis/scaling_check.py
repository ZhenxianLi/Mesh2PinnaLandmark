"""Closed-form scaling of the cached operators against recomputation on a scaled HUTUBS crop (claim C3).

    python scripts/analysis/scaling_check.py [--ears pp02_left] [--scales 1.08 0.92] [--k-eig 128]
        [--out RUNS_DIR/analysis/scaling_check.json]

tests/test_deep_operators.py checks pinna205.deep.data.scale_ops on a synthetic blob; this script repeats the
check on real crops of the ear cache, at the extremes of the scaling augmentation of the surface line. For
every ear and scale: the operators of the scaled crop are recomputed (pinna205.deep.operators.compute_operators)
and compared with the cached operators scaled in closed form. Reported: the largest relative difference of the
vertex areas, of the eigenvalues (the zero eigenvalue excluded), of the gradient operators (entries, relative
to the largest entry), of the eigenvectors (sign-aligned, first ten, relative to the largest entry), and of
the diffusion of a random signal for several times, which is the operation the network applies and does not
depend on the sign or order of degenerate eigenvectors. The curvature feature (clipped at 1/mm, smoothed and
standardised per mesh) is compared as well: it is scale-free except where the clipping is active, so its change
is reported as a distribution over the vertices together with the share of clipped vertices.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import trimesh

from pinna205 import curvature, report
from pinna205.config import RUNS_DIR
from pinna205.deep import data, operators
from pinna205.earset import EarSet, cache_path
from pinna205.schema import SCHEMA

TIMES = (0.01, 0.1, 1.0, 10.0)


def rel_max(x, ref) -> float:
    x, ref = np.asarray(x, float), np.asarray(ref, float)
    return float(np.abs(x - ref).max() / max(np.abs(ref).max(), 1e-300))


def sparse_rel_max(t, ref) -> float:
    """Largest entry of (t - ref) over the largest entry of ref, for a sparse torch tensor t and a scipy sparse
    matrix ref, without densifying either (the gradient operators are V x V)."""
    t = t.coalesce()
    idx, val = t.indices().numpy(), t.values().double().numpy()
    a = sp.coo_matrix((val, (idx[0], idx[1])), shape=tuple(t.shape)).tocsr()
    d = a - sp.csr_matrix(ref, dtype=float)
    return float(np.abs(d.data).max() / max(np.abs(ref.data).max(), 1e-300)) if d.nnz else 0.0


def diffusion(evecs, evals, mass, f, t) -> np.ndarray:
    return evecs @ (np.exp(-t * evals) * (evecs.T @ (mass * f)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ears", nargs="+", default=["pp02_left"])
    ap.add_argument("--scales", nargs="+", type=float, default=[1.08, 0.92])
    ap.add_argument("--k-eig", type=int, default=128)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "scaling_check.json")
    a = ap.parse_args()
    torch.set_num_threads(1)

    es = EarSet(ears=a.ears)
    inputs = {e: cache_path(e) for e in a.ears}
    results = {}
    rng = np.random.default_rng(0)
    for ear in es:
        m = ear.mesh
        t0 = time.time()
        base = operators.compute_operators(m, k_eig=a.k_eig)
        ops, _, curv = data.operator_tensors(base, "cpu", a.k_eig)
        f = rng.normal(size=len(m.vertices))
        rows = {}
        for s in a.scales:
            c = m.vertices.mean(axis=0)
            scaled_mesh = trimesh.Trimesh(vertices=(m.vertices - c) * s + c, faces=m.faces, process=False)
            rec = operators.compute_operators(scaled_mesh, k_eig=a.k_eig)
            scaled_ops = data.scale_ops(ops, s)
            sc = {k: v.double().numpy() for k, v in scaled_ops.items() if not v.is_sparse}
            _, _, curv_rec = data.operator_tensors(rec, "cpu", a.k_eig)
            dc = np.abs(curv.numpy()[:, 0] - curv_rec.numpy()[:, 0])          # standardised units
            evals_rel = float(np.abs(sc["evals"][1:] - rec.eigenvalues[1:]).max() / np.abs(rec.eigenvalues[1:]).max())
            sign = np.sign(np.sum(sc["evecs"][:, :10] * rec.eigenvectors[:, :10], axis=0))
            evecs_rel = rel_max(sc["evecs"][:, :10], rec.eigenvectors[:, :10] * sign)
            diff = {}
            for t in TIMES:
                d_sc = diffusion(sc["evecs"], sc["evals"], sc["mass"], f, t)
                d_rec = diffusion(rec.eigenvectors, rec.eigenvalues, rec.mass, f, t)
                diff[str(t)] = float(np.linalg.norm(d_sc - d_rec) / np.linalg.norm(d_rec))
            row = {"scale": s, "vertices": int(len(m.vertices)),
                   "xyz_max_abs_mm": float(np.abs(sc["xyz"] - rec.vertices).max()),
                   "mass_max_rel": float(np.abs(sc["mass"] / rec.mass - 1).max()),
                   "evals_max_rel": evals_rel, "evecs_first10_max_rel": evecs_rel,
                   "grad_x_max_rel": sparse_rel_max(scaled_ops["grad_x"], rec.grad_x),
                   "grad_y_max_rel": sparse_rel_max(scaled_ops["grad_y"], rec.grad_y),
                   "diffusion_rel_rms": diff,
                   "curvature_feature_max_abs": float(dc.max()), "curvature_feature_p99_abs": float(np.percentile(dc, 99)),
                   "curvature_feature_median_abs": float(np.median(dc)),
                   "curvature_feature_share_changed_above_0.1": float(np.mean(dc > 0.1)),
                   "curvature_share_clipped": float(np.mean(np.abs(curvature.mean_curvature(m, clip=None)) >= 1.0))}
            row["max_rel_over_operators"] = max(row["mass_max_rel"], row["evals_max_rel"], row["grad_x_max_rel"],
                                                row["grad_y_max_rel"], row["evecs_first10_max_rel"])
            rows[str(s)] = row
            print(f"  {ear.ear} s={s}: mass {row['mass_max_rel']:.1e} evals {row['evals_max_rel']:.1e} evecs "
                  f"{row['evecs_first10_max_rel']:.1e} grad {max(row['grad_x_max_rel'], row['grad_y_max_rel']):.1e} "
                  f"diffusion {max(diff.values()):.1e} curvature {row['curvature_feature_max_abs']:.1e}", flush=True)
        results[ear.ear] = {"scales": rows, "seconds": round(time.time() - t0, 1)}
    overall = max(r["max_rel_over_operators"] for e in results.values() for r in e["scales"].values())
    overall_diff = max(v for e in results.values() for r in e["scales"].values() for v in r["diffusion_rel_rms"].values())
    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "k_eig": a.k_eig, "scales": a.scales,
           "ears": results, "max_rel_over_operators": overall, "max_diffusion_rel_rms": overall_diff,
           "provenance": report.provenance_record("scripts/analysis/scaling_check.py", inputs)}
    report.write_json(a.out, doc, digits=12)
    print(f"largest relative difference over the operators {overall:.2e}; diffusion {overall_diff:.2e}; written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
