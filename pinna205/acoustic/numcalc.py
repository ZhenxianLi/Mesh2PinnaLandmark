"""Projects of NumCalc, the boundary-element solver of Mesh2HRTF: writing, solving, reading.

A project is the folder layout of Mesh2HRTF: ObjectMeshes/Reference/{Nodes,Elements}.txt (the mesh, in metres),
EvaluationGrids/<grid>/{Nodes,Elements}.txt and NumCalc/source_1/NC.inp, in the format that Mesh2HRTF 1.x
writes for a vibrating element as the source (reciprocal HRTFs, multilevel fast multipole method by default).
NumCalc solves one frequency step per call (`NumCalc -istart k -iend k`, run in NumCalc/source_1), so the
steps of a project run as parallel processes; each step writes be.out/be.<k>/pEvalGrid (pressure on the grid)
and a log NC<k>-<k>.out. project.json records the frequencies, the source element and the medium.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .spectra import RHO, SOURCE_VELOCITY, SPEED_OF_SOUND

METHODS = {"BEM": 0, "SL-FMM BEM": 1, "ML-FMM BEM": 4}
GRID = "Grid"
SOURCE = Path("NumCalc") / "source_1"
BOUNDARY_FILES = ("pBoundary", "vBoundary")


def numcalc_path() -> str:
    """The solver: P205_NUMCALC, or NumCalc on the PATH."""
    return os.environ.get("P205_NUMCALC", "NumCalc")


def _first_id(n: int) -> int:
    """First node and element number of the grid: above every number of the mesh, as Mesh2HRTF requires."""
    return max(200000, 10 ** len(str(n)))


def write_project(root, vertices_mm, faces, source_face: int, freqs, grid_points_m, method: str = "ML-FMM BEM",
                  speed_of_sound: float = SPEED_OF_SOUND, rho: float = RHO, title: str = "pinna205") -> Path:
    """Write a project for the mesh (mm; written in m) with element `source_face` vibrating, solved at `freqs` (Hz)
    and evaluated at `grid_points_m` (n, 3)."""
    root = Path(root)
    V = np.asarray(vertices_mm, float) * 1e-3
    F = np.asarray(faces, np.int64)
    P = np.asarray(grid_points_m, float)
    freqs = [float(f) for f in freqs]
    if not 0 <= source_face < len(F):
        raise ValueError(f"source element {source_face} not in a mesh of {len(F)} elements")
    for d in ("ObjectMeshes/Reference", f"EvaluationGrids/{GRID}", str(SOURCE)):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "ObjectMeshes/Reference/Nodes.txt").write_text(
        f"{len(V)}\n" + "".join(f"{i} {x:.7f} {y:.7f} {z:.7f}\n" for i, (x, y, z) in enumerate(V)))
    (root / "ObjectMeshes/Reference/Elements.txt").write_text(
        f"{len(F)}\n" + "".join(f"{i} {a} {b} {c} 0 0 0\n" for i, (a, b, c) in enumerate(F)))
    start = _first_id(max(len(V), len(F)))
    n = len(P)
    ne = n // 3 + (1 if n % 3 else 0)       # grid elements only satisfy the format; every node is evaluated
    (root / f"EvaluationGrids/{GRID}/Nodes.txt").write_text(
        f"{n}\n" + "".join(f"{start + i} {x:.9f} {y:.9f} {z:.9f}\n" for i, (x, y, z) in enumerate(P)))
    (root / f"EvaluationGrids/{GRID}/Elements.txt").write_text(
        f"{ne}\n" + "".join(f"{start + i} {(3 * i) % n + start} {(3 * i + 1) % n + start} {(3 * i + 2) % n + start}"
                             f" 2 0 1\n" for i in range(ne)))
    lines = ["##-------------------------------------------", f"## This file was created by {title}",
             "##-------------------------------------------", "Mesh2HRTF 1.0.0", "##", title, "##",
             "## Controlparameter I", "0 0 0 0 7 0", "##",
             "## Controlparameter II", f"1 {len(freqs)} 0.000001 0.00e+00 1 0 0", "##",
             "## Load Frequency Curve ", f"0 {len(freqs) + 1}", "0.000000 0.000000e+00 0.0"]
    lines += [f"{0.000001 * (i + 1):f} {f / 10000:f}e+04 0.0" for i, f in enumerate(freqs)]
    lines += ["##", "## 1. Main Parameters I", f"2 {len(F) + ne} {len(V) + n} 0 0 2 1 {METHODS[method]} 0", "##",
              "## 2. Main Parameters II", "0 0 0 0.0000e+00 0 0 0", "##",
              "## 3. Main Parameters III", "0 0 0 0", "##",
              "## 4. Main Parameters IV", f"{speed_of_sound} {rho}e+00 1.0 0.0e+00 0.0 e+00 0.0e+00 0.0e+00", "##",
              "NODES", "../../ObjectMeshes/Reference/Nodes.txt", f"../../EvaluationGrids/{GRID}/Nodes.txt", "##",
              "ELEMENTS", "../../ObjectMeshes/Reference/Elements.txt", f"../../EvaluationGrids/{GRID}/Elements.txt",
              "##", "# SYMMETRY", "# 0 0 0", "# 0.0000e+00 0.0000e+00 0.0000e+00", "##",
              "BOUNDARY", "# ear velocity source",
              f"ELEM {source_face} TO {source_face} VELO {SOURCE_VELOCITY} -1 0.0 -1",
              "RETU", "##", "# CURVES", "##", "POST PROCESS", "##", "END"]
    (root / SOURCE / "NC.inp").write_text("\n".join(lines) + "\n")
    a, b, c = V[F[source_face]]
    meta = {"frequencies_hz": freqs, "source_face": int(source_face),
            "source_area_m2": float(0.5 * np.linalg.norm(np.cross(b - a, c - a))),
            "source_velocity_m_s": SOURCE_VELOCITY, "speed_of_sound_m_s": speed_of_sound, "density_kg_m3": rho,
            "method": method, "nodes": len(V), "elements": len(F), "grid_points": n}
    (root / "project.json").write_text(json.dumps(meta, indent=1))
    return root


def step_done(root, k: int) -> bool:
    return (Path(root) / SOURCE / "be.out" / f"be.{k}" / "pEvalGrid").exists()


def solve(root, steps=None, workers: int = 1, numcalc: str | None = None, keep_boundary: bool = False,
          log=print) -> dict:
    """Run NumCalc on the steps (1-based; default all) not solved yet, `workers` at a time.

    Steps start alternately from the lowest and the highest frequency, so that the processes running together
    do not all need the memory of the highest frequencies. The pressure and velocity on the mesh (pBoundary,
    vBoundary) are deleted after each step unless `keep_boundary`: the study reads only the grid, and the mesh
    files would fill the disk. Returns {step: (return code, seconds)}.
    """
    root = Path(root)
    meta = json.loads((root / "project.json").read_text())
    steps = list(range(1, len(meta["frequencies_hz"]) + 1)) if steps is None else list(steps)
    todo = sorted(k for k in steps if not step_done(root, k))
    todo = [todo[i // 2] if i % 2 == 0 else todo[-1 - i // 2] for i in range(len(todo))]   # low, high, low, ...
    exe = numcalc or numcalc_path()
    t0 = time.time()

    def run(k):
        t = time.time()
        with open(root / SOURCE / f"NC{k}-{k}.stdout", "w") as out:
            r = subprocess.run([exe, "-istart", str(k), "-iend", str(k)], cwd=root / SOURCE, stdout=out,
                               stderr=subprocess.STDOUT)
        if not keep_boundary:
            for name in BOUNDARY_FILES:
                (root / SOURCE / "be.out" / f"be.{k}" / name).unlink(missing_ok=True)
        return k, r.returncode, time.time() - t

    done = {}
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        for k, rc, secs in ex.map(run, todo):
            done[k] = (rc, secs)
            log(f"step {k}/{len(meta['frequencies_hz'])} ({meta['frequencies_hz'][k - 1]:.0f} Hz) rc {rc} "
                f"{secs:.0f} s, elapsed {time.time() - t0:.0f} s")
    return done


def read_grid_pressure(path) -> tuple[np.ndarray, np.ndarray]:
    """(node numbers, complex pressure) of one pEvalGrid file: rows of node number, real, imaginary part;
    header lines have fewer than three fields."""
    ids, p = [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0].startswith("Mesh"):
            continue
        ids.append(int(float(parts[0])))
        p.append(complex(float(parts[1]), float(parts[2])))
    return np.array(ids, int), np.array(p, complex)


_LOG = {"frequency_hz": r"Frequency = ([0-9.eE+-]+) Hz", "iterations": r"number of iterations = (\d+)",
        "relative_error": r"relative error = ([0-9.eE+-]+)", "seconds": r"Total\s+:\s+([0-9.eE+-]+)"}


def read_log(path) -> dict:
    """Frequency, iterations, relative error, total time and convergence of one step from its NC<k>-<k>.out."""
    p = Path(path)
    text = p.read_text(errors="replace") if p.exists() else ""
    out = {}
    for key, rx in _LOG.items():
        m = re.findall(rx, text)
        out[key] = float(m[-1]) if m else float("nan")
    out["converged"] = bool(text) and "Maximum number of iterations is reached" not in text
    return out


def read_results(root) -> dict:
    """Pressure on the grid (grid points, frequencies), and per step the log figures, of a solved project;
    steps without a result hold NaN."""
    root = Path(root)
    meta = json.loads((root / "project.json").read_text())
    n_steps, n = len(meta["frequencies_hz"]), meta["grid_points"]
    P = np.full((n, n_steps), np.nan + 0j)
    logs = []
    for k in range(1, n_steps + 1):
        f = root / SOURCE / "be.out" / f"be.{k}" / "pEvalGrid"
        if f.exists():
            ids, p = read_grid_pressure(f)
            if len(p) != n:
                raise ValueError(f"{f}: {len(p)} values for {n} grid points")
            P[:, k - 1] = p[np.argsort(ids)]
        logs.append(read_log(root / SOURCE / f"NC{k}-{k}.out"))
    return {"frequencies_hz": np.array(meta["frequencies_hz"]), "pressure": P,
            "source_area_m2": meta["source_area_m2"], "logs": logs, "meta": meta}
