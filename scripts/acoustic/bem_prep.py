"""Boundary-element meshes of the ears of the acoustic study.

    python scripts/acoustic/bem_prep.py [--study [--preds PATH]] [--perturbation] [--ears EAR ...]
        [--remesh] [--workers 2] [--z-cut Z]

--study chooses the study ears from the out-of-fold errors of the delivered estimator (--preds, default
RUNS_DIR/assembly/oof.npz) by the registered rule (pinna205.acoustic.design.select_study_ears) and writes them,
with their errors and quantiles, to RUNS_DIR/acoustic/study_ears.json. --perturbation draws the ears of the
perturbation experiment (design.select_perturbation_ears, independent of any estimator) and writes
RUNS_DIR/acoustic/perturbation_ears.json. --ears names further ears. For every ear the head is remeshed for the
solver around that ear (pinna205.acoustic.mesh; no neck cut unless --z-cut) and written to
RUNS_DIR/acoustic/meshes/<ear>/base.npz, with base.json: element counts and quality, the source element, and
how far the published pinna surface lies from the remeshed one. An ear whose base.npz exists is skipped.
--remesh also writes remesh.npz and remesh.json: the same head remeshed independently with edges 5 % shorter,
whose difference to the base mesh after solving is the remeshing floor of the ear.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pinna205 import crop, folds, io, metric, provenance
from pinna205.acoustic import design, mesh
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"
MESHES = OUT / "meshes"
PREDS = RUNS_DIR / "assembly" / "oof.npz"
REMESH_SCALE = 0.95


def oof_errors(path) -> tuple[list[str], np.ndarray]:
    """Mean landmark error of every ear in an out-of-fold prediction file (canonical frame)."""
    d = io.load_preds(path)
    names = list(d["names"])
    if sorted(names) != sorted(folds.ears()) or (np.asarray(d["fold"]) < 0).any():
        raise ValueError(f"{path}: out-of-fold predictions of all {len(folds.ears())} ears expected")
    gts = np.stack([crop.mirror_points(io.load_label(e)) if e.endswith("_right") else io.load_label(e)
                    for e in names])
    return names, metric.ear_errors(d["points"], gts)


def prepare(ear: str, z_cut: float | None, remesh: bool = False) -> dict:
    out = MESHES / ear
    todo = [("base", 1.0)] + ([("remesh", REMESH_SCALE)] if remesh else [])
    todo = [(name, scale) for name, scale in todo if not (out / f"{name}.npz").exists()]
    if todo:
        subject, _ = io.split_ear(ear)
        head = io.load_head(subject)
    for name, scale in todo:
        t = time.time()
        bem, report = mesh.prepare(head, io.load_label(ear), ear, z_cut=z_cut, fine=mesh.FINE * scale,
                                   coarse=mesh.COARSE * scale)
        report.update(ear=ear, edge_scale=scale, seconds=round(time.time() - t, 1),
                      pinna_deviation=mesh.surface_deviation(head, bem.trimesh(), bem.ear_centroid))
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(report, indent=1))
        bem.save(out / f"{name}.npz")
    return json.loads((out / "base.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--perturbation", action="store_true")
    ap.add_argument("--ears", nargs="+", default=[])
    ap.add_argument("--preds", type=Path, default=PREDS)
    ap.add_argument("--remesh", action="store_true", help="also an independent remeshing (remeshing floor)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--z-cut", type=float, default=None, help="cut the head below this height (mm) and cap it")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ears = list(a.ears)
    if a.study:
        names, err = oof_errors(a.preds)
        chosen = design.select_study_ears(names, err)
        q = np.quantile(err, (np.arange(len(chosen)) + 0.5) / len(chosen))
        doc = {"rule": " ".join(design.select_study_ears.__doc__.split()), "preds": str(a.preds),
               "preds_sha256": provenance.file_hash(a.preds), "generated": provenance.now(),
               "code": provenance.code_version(),
               "ears": [{"ear": e, "error_mm": float(err[names.index(e)]), "quantile_level": (k + 0.5) / len(chosen),
                         "quantile_mm": float(q[k])} for k, e in enumerate(chosen)]}
        (OUT / "study_ears.json").write_text(json.dumps(doc, indent=1))
        print("study ears:", ", ".join(f"{e} ({err[names.index(e)]:.2f} mm)" for e in chosen), flush=True)
        ears += chosen
    if a.perturbation:
        chosen = design.select_perturbation_ears(folds.ears())
        (OUT / "perturbation_ears.json").write_text(json.dumps(
            {"seed": design.PERTURBATION_SEED, "ears": chosen, "generated": provenance.now()}, indent=1))
        print("perturbation ears:", ", ".join(chosen), flush=True)
        ears += chosen
    ears = list(dict.fromkeys(ears))
    if not ears:
        ap.error("no ears: give --study, --perturbation or --ears")
    failed = []
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        jobs = {ear: ex.submit(prepare, ear, a.z_cut, a.remesh) for ear in ears}
        for ear, job in jobs.items():
            try:
                r = job.result()
            except Exception as e:      # one ear must not stop the others; the rerun retries it
                failed.append(ear)
                print(f"{ear}: FAILED: {e}", flush=True)
                continue
            print(f"{r['ear']}: {r['faces']} faces, aspect max {r['aspect_max']:.1f}, source element "
                  f"{r['canal_area_mm2']:.2f} mm^2, pinna deviation p95 {r['pinna_deviation']['p95_mm']:.2f} mm",
                  flush=True)
    if failed:
        print(f"{len(failed)} ears failed: {' '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
