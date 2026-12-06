"""Solve one mesh variant of one ear with NumCalc.

    python scripts/acoustic/bem_run.py EAR VARIANT [--workers 8] [--freqs 3000 15000 250] [--numcalc PATH]
        [--method "ML-FMM BEM"] [--speed-of-sound 346.18] [--tag NAME] [--keep-boundary]

The mesh is RUNS_DIR/acoustic/meshes/<ear>/base.npz with the vertices of <variant>.npz (VARIANT base: the mesh
itself), or <variant>.npz itself when it is a whole mesh (remesh); its source element is the blocked ear canal
of that ear. The project goes to
RUNS_DIR/acoustic/bem/<ear>__<variant>/, with the evaluation grid of pinna205.acoustic.grid (also saved there as
grid.json), and its frequency steps run as `--workers` NumCalc processes at a time (NumCalc from --numcalc,
P205_NUMCALC or the PATH). A rerun solves only the steps without a result. When every step has a result,
run.json is written last (timings, return codes, steps that did not converge): the marker of a finished run.
The exit code is 1 when a step failed. --tag appends a name to the run folder, for runs with other settings
(another speed of sound, another method) of the same mesh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from pinna205 import provenance
from pinna205.acoustic import design, grid, mesh, numcalc, spectra
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"


def run_dir(ear: str, variant: str, tag: str = ""):
    return OUT / "bem" / f"{ear}__{variant}{'_' + tag if tag else ''}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ear")
    ap.add_argument("variant")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--freqs", type=float, nargs=3, default=None, metavar=("FIRST", "LAST", "STEP"),
                    help="Hz; default: pinna205.acoustic.design.FREQUENCIES_HZ")
    ap.add_argument("--numcalc", default=None)
    ap.add_argument("--method", default="ML-FMM BEM", choices=list(numcalc.METHODS))
    ap.add_argument("--speed-of-sound", type=float, default=spectra.SPEED_OF_SOUND, help="m/s")
    ap.add_argument("--tag", default="")
    ap.add_argument("--keep-boundary", action="store_true")
    a = ap.parse_args()
    freqs = design.FREQUENCIES_HZ if a.freqs is None else tuple(np.arange(a.freqs[0], a.freqs[1] + 1e-6, a.freqs[2]))
    root = run_dir(a.ear, a.variant, a.tag)
    if not (root / "project.json").exists():
        bem = mesh.BemMesh.load(OUT / "meshes" / a.ear / "base.npz")
        V = bem.vertices
        if a.variant != "base":
            path = OUT / "meshes" / a.ear / f"{a.variant}.npz"
            if "faces" in np.load(path).files:
                bem = mesh.BemMesh.load(path)
                V = bem.vertices
            else:
                V = np.load(path)["vertices"]
        g = grid.hutubs_grid()
        numcalc.write_project(root, V, bem.faces, bem.canal_face, freqs, g.points(), method=a.method,
                              speed_of_sound=a.speed_of_sound, title=f"{a.ear} {a.variant}")
        g.save(root / "grid.json")
    t0 = time.time()
    done = numcalc.solve(root, workers=a.workers, numcalc=a.numcalc, keep_boundary=a.keep_boundary,
                         log=lambda s: print(s, flush=True))
    meta = json.loads((root / "project.json").read_text())
    n = len(meta["frequencies_hz"])
    missing = [k for k in range(1, n + 1) if not numcalc.step_done(root, k)]
    failed = sorted(k for k, (rc, _) in done.items() if rc != 0)
    logs = [numcalc.read_log(root / numcalc.SOURCE / f"NC{k}-{k}.out") for k in range(1, n + 1)]
    print(f"{a.ear} {a.variant}: {n - len(missing)}/{n} steps solved, {time.time() - t0:.0f} s"
          f"{'; failed ' + str(failed) if failed else ''}", flush=True)
    if missing:
        return 1
    (root / "run.json").write_text(json.dumps({
        "ear": a.ear, "variant": a.variant + ("_" + a.tag if a.tag else ""), "steps": n, "workers": a.workers,
        "speed_of_sound_m_s": a.speed_of_sound, "finished": provenance.now(),
        "code": provenance.code_version(), "wall_seconds_this_call": round(time.time() - t0, 1),
        "step_seconds": [log["seconds"] for log in logs],
        "cpu_hours": round(float(np.nansum([log["seconds"] for log in logs])) / 3600, 3),
        "not_converged": [k for k, log in enumerate(logs, 1) if not log["converged"]],
        "max_relative_error": float(np.nanmax([log["relative_error"] for log in logs]))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
