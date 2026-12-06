"""Controlled perturbation: the pinna moved by smooth random displacements purely along or purely across the
contours, of equal size.

    python scripts/acoustic/perturbation_study.py --write [--ears EAR ...] [--length 5]
    python scripts/acoustic/perturbation_study.py --analyse

--write: for every ear of RUNS_DIR/acoustic/perturbation_ears.json (bem_prep.py --perturbation) or --ears, and
for every kind (along, across), root-mean-square size (0.5, 1, 2 mm) and seed (0, 1, 2) of
pinna205.acoustic.design, the landmark displacements of pinna205.acoustic.warp.smooth_random (correlation length
--length mm; for one seed the two kinds come from the same random field) move the base mesh with the deformer of
the study. Writes RUNS_DIR/acoustic/meshes/<ear>/<variant>.npz (variant e.g. across_100_s2) and
perturbation_<ear>.json: per variant the size at the landmarks, the size the surface receives there, and the
mesh quality. A variant with a face turned over is not written.
--analyse: after collect.py, every perturbed mesh against its base mesh (spectral distance per direction, its
median over the directions, N1 shift), written to RUNS_DIR/acoustic/perturbation.json with summaries per kind
and size (median and range over ears and seeds) and the ratio across / along of the spectral change, paired by
ear, size and seed. When a remeshed copy of the base mesh was solved (bem_prep.py --remesh), its change is the
remeshing floor of that ear.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from pinna205 import io, provenance
from pinna205.acoustic import design, mesh, results, warp
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"


def write(ears, length: float) -> list[str]:
    """Writes the perturbed meshes; returns the ears without a base mesh."""
    missing = []
    for ear in ears:
        d = OUT / "meshes" / ear
        if not (d / "base.npz").exists():
            print(f"{ear}: no base mesh (bem_prep.py), skipped", flush=True)
            missing.append(ear)
            continue
        bem = mesh.BemMesh.load(d / "base.npz")
        gt = io.load_label(ear)
        report = {"ear": ear, "correlation_length_mm": length, "variants": {}}
        for kind in design.PERTURBATION_KINDS:
            for rms in design.PERTURBATION_RMS_MM:
                for seed in design.PERTURBATION_SEEDS:
                    name = design.perturbation_variant(kind, rms, seed)
                    disp = warp.smooth_random(gt, rms, kind, seed, length)
                    V = warp.warp(bem.vertices, gt, disp)
                    q = warp.quality(bem.vertices, V, bem.faces)
                    q.update(landmark_rms_mm=float(np.sqrt(np.mean((disp ** 2).sum(1)))),
                             surface_rms_at_landmarks_mm=float(np.sqrt(np.mean((warp.field(gt, gt, disp) ** 2)
                                                                                .sum(1)))),
                             fidelity=warp.fidelity(gt, disp), source_area_mm2=bem.canal_area(V))
                    report["variants"][name] = q
                    if q["flipped_faces"]:
                        print(f"{ear} {name}: {q['flipped_faces']} faces turned over, not written", flush=True)
                        continue
                    np.savez_compressed(d / f"{name}.npz", vertices=V)
        (d / f"perturbation_{ear}.json").write_text(json.dumps(report, indent=1))
        sizes = {k: v["surface_rms_at_landmarks_mm"] for k, v in report["variants"].items()}
        print(f"{ear}: {len(sizes)} variants; surface size at the landmarks "
              f"{min(sizes.values()):.2f}-{max(sizes.values()):.2f} mm", flush=True)
    return missing


def summary(values) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def analyse(ears) -> dict:
    res = results.load()
    runs, remesh = {}, {}
    for ear in ears:
        if not res.has(ear, "base"):
            continue
        base = res.level(ear, "base")
        if res.has(ear, "remesh"):
            remesh[ear] = results.compare(res.level(ear, "remesh"), base, res.freqs, res.grid)
        for name in design.perturbation_variants():
            if res.has(ear, name):
                runs[f"{ear}__{name}"] = results.compare(res.level(ear, name), base, res.freqs, res.grid)
    by, ratios = {}, {}
    for tag, r in runs.items():
        ear, name = tag.split("__")
        kind, rms, seed = design.parse_perturbation_variant(name)
        by.setdefault((kind, rms), []).append(r)
        along = runs.get(f"{ear}__{design.perturbation_variant('along', rms, seed)}")
        if kind == "across" and along:
            ratios.setdefault(rms, []).append(r["sd_median_db"] / along["sd_median_db"])
    return {"generated": provenance.now(), "code": provenance.code_version(), "ears": list(ears), "runs": runs,
            "remesh_floor": remesh,
            "by_kind_and_size": {f"{k}_{rms:g}mm": {"sd_median_db": summary(x["sd_median_db"] for x in v),
                                                    "n1_shift": summary(x["n1_shift"] for x in v)}
                                 for (k, rms), v in sorted(by.items())},
            "across_over_along": {f"{rms:g}mm": summary(v) for rms, v in sorted(ratios.items())}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--analyse", action="store_true")
    ap.add_argument("--ears", nargs="+", default=None)
    ap.add_argument("--length", type=float, default=warp.CORRELATION, help="correlation length, mm")
    a = ap.parse_args()
    ears = a.ears or json.loads((OUT / "perturbation_ears.json").read_text())["ears"]
    if a.write:
        return 1 if write(ears, a.length) else 0
    doc = analyse(ears)
    (OUT / "perturbation.json").write_text(json.dumps(doc, indent=1))
    for key, s in doc["by_kind_and_size"].items():
        sd = s["sd_median_db"]
        if sd["n"]:
            print(f"{key}: spectral change median {sd['median']:.2f} dB ({sd['min']:.2f}-{sd['max']:.2f}), n {sd['n']}")
    for key, s in doc["across_over_along"].items():
        print(f"across / along at {key}: median {s['median']:.1f} ({s['min']:.1f}-{s['max']:.1f})")
    print(f"written {OUT / 'perturbation.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
