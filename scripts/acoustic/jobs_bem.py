"""Job lists of the boundary-element runs, one list per phase, for scripts/box/queue.py.

    python scripts/acoustic/jobs_bem.py PHASE [--workers 8] [--freqs FIRST LAST STEP] > jobs_bem_PHASE.txt
    python scripts/box/queue.py jobs_bem_PHASE.txt --slots S --threads 1

Phases, in this order (a phase lists its jobs from the files the phases before it wrote):
  perturbation  one slot: meshes of the perturbation ears and their remeshed copies, perturbed variants;
                needs no estimator
  study         one slot: study ears from the estimator's out-of-fold predictions (RUNS_DIR/assembly/oof.npz),
                their meshes and warped variants
  solve         one job per ear and mesh variant written so far, each running --workers NumCalc processes:
                give queue.py --slots = cores / workers; a process needs up to about 2 GB at 15 kHz.
                --freqs (Hz) replaces the frequencies of the study, for a short smoke test
  analyse       one slot: collection of the runs, numbers of the study and of the perturbation experiment,
                figures
A job is skipped when its marker exists: run.json of a solved run, or RUNS_DIR/box/<name>.done, written only
after the command succeeded. Lines have the format of scripts/box/jobs.py.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys

from pinna205.acoustic import design
from pinna205.config import REPO_ROOT, RUNS_DIR

PY = sys.executable
MARKS = RUNS_DIR / "box"
OUT = RUNS_DIR / "acoustic"


def script(name: str, *args) -> list[str]:
    return [PY, str(REPO_ROOT / "scripts" / "acoustic" / name), *map(str, args)]


def job(name: str, command: list[str], marker=None) -> str:
    """One line of a job file; without a marker of its own the command touches RUNS_DIR/box/<name>.done."""
    if marker is None:
        marker = MARKS / f"{name}.done"
        command = ["bash", "-c", f"{shlex.join(command)} && mkdir -p {shlex.quote(str(MARKS))} "
                                 f"&& touch {shlex.quote(str(marker))}"]
    return f"{name} {marker} {shlex.join(command)}"


def ears_of(name: str) -> list[str]:
    path = OUT / name
    if not path.exists():
        return []
    doc = json.loads(path.read_text())
    return [e["ear"] if isinstance(e, dict) else e for e in doc["ears"]]


def perturbation(a) -> list[str]:
    return [job("bem_prep_perturbation", script("bem_prep.py", "--perturbation", "--remesh", "--workers", 2)),
            job("bem_perturb_write", script("perturbation_study.py", "--write"))]


def study(a) -> list[str]:
    return [job("bem_prep_study", script("bem_prep.py", "--study", "--workers", 2)),
            job("bem_warp_study", script("bem_warp.py"))]


def solve(a) -> list[str]:
    runs = []
    for ear in ears_of("study_ears.json"):
        runs += [(ear, v) for v in design.VARIANTS]
    for ear in ears_of("perturbation_ears.json"):
        runs += [(ear, v) for v in ("base", "remesh", *design.perturbation_variants())]
    out = []
    for ear, variant in dict.fromkeys(runs):
        if not (OUT / "meshes" / ear / f"{variant}.npz").exists():
            continue
        freqs = ["--freqs", *a.freqs] if a.freqs else []
        out.append(job(f"bem_{ear}__{variant}", script("bem_run.py", ear, variant, "--workers", a.workers, *freqs),
                       OUT / "bem" / f"{ear}__{variant}" / "run.json"))
    return out


def analyse(a) -> list[str]:
    out = [job("bem_collect", script("collect.py"))]
    study_ears = ears_of("study_ears.json")
    if study_ears:
        out += [job("bem_study", script("acoustic_study.py")), job("bem_maps", script("map_figure.py"))]
        out += [job(f"bem_warp_figure_{study_ears[len(study_ears) // 2]}",
                    script("warp_figure.py", study_ears[len(study_ears) // 2]))]
    pert = ears_of("perturbation_ears.json")
    if pert:
        out += [job("bem_perturb_analyse", script("perturbation_study.py", "--analyse"))]
        out += [job(f"bem_warp_figure_{pert[0]}_{v}", script("warp_figure.py", pert[0], "--variant", v))
                for v in (design.perturbation_variant(k, 1.0, 0) for k in design.PERTURBATION_KINDS)]
    return out


PHASES = {"perturbation": perturbation, "study": study, "solve": solve, "analyse": analyse}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--workers", type=int, default=8, help="NumCalc processes per run")
    ap.add_argument("--freqs", type=float, nargs=3, default=None, metavar=("FIRST", "LAST", "STEP"))
    a = ap.parse_args(argv)
    print(f"# phase {a.phase}, written by scripts/acoustic/jobs_bem.py")
    for line in PHASES[a.phase](a):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
