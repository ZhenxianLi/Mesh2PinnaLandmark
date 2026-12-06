"""Design of the acoustic study: the ears, the mesh variants and the frequencies.

Study ears: chosen by `select_study_ears` from the out-of-fold errors of the delivered estimator, one ear per
error decile. Every study ear is solved four times: the prepared mesh (base), and the mesh with the pinna moved
by the estimator's out-of-fold error (full), by its component across the contours (across) and by its component
along them (along). Perturbation experiment: on the ears of `select_perturbation_ears`, smooth random landmark
displacements purely along or purely across the contours, of root-mean-square 0.5, 1 and 2 mm, three seeds
each, moved by the same deformer (pinna205.acoustic.warp). Frequencies: 3 to 15 kHz in steps of 250 Hz.
"""
from __future__ import annotations

import numpy as np

N_STUDY_EARS = 10
VARIANTS = ("base", "full", "across", "along")
PERTURBATION_RMS_MM = (0.5, 1.0, 2.0)
PERTURBATION_KINDS = ("along", "across")
PERTURBATION_SEEDS = (0, 1, 2)
N_PERTURBATION_EARS = 3
PERTURBATION_SEED = 0
FREQUENCIES_HZ = tuple(float(f) for f in np.arange(3000.0, 15000.0 + 1.0, 250.0))


def select_study_ears(ears, errors, n: int = N_STUDY_EARS) -> list[str]:
    """One ear per error decile (for n = 10): for k = 0 .. n-1, the ear whose error is closest to the quantile
    (k + 0.5) / n of the errors of all ears (numpy's linear quantile), i.e. the middle of the k-th of n bins of
    equal count. Ties go to the smaller error, then to the name; an ear already chosen is passed over for the next
    closest. Returned in the order of the quantiles."""
    names = [str(e) for e in ears]
    err = np.asarray(errors, float)
    if len(names) != len(err) or len(set(names)) != len(names):
        raise ValueError("one error per distinct ear expected")
    if not 0 < n <= len(names) or not np.isfinite(err).all():
        raise ValueError(f"cannot choose {n} of {len(names)} ears")
    chosen: list[str] = []
    for q in np.quantile(err, (np.arange(n) + 0.5) / n):
        order = sorted(range(len(names)), key=lambda i: (abs(err[i] - q), err[i], names[i]))
        chosen.append(next(names[i] for i in order if names[i] not in chosen))
    return chosen


def select_perturbation_ears(ears, n: int = N_PERTURBATION_EARS, seed: int = PERTURBATION_SEED) -> list[str]:
    """`n` ears of `n` different subjects, drawn with a fixed seed from the included ears. The draw does not depend
    on any estimator, so the experiment can run before the estimator is trained."""
    names = sorted({str(e) for e in ears}, key=lambda e: (int(e.split("_")[0][2:]), e))
    subjects = sorted({e.rsplit("_", 1)[0] for e in names}, key=lambda s: int(s[2:]))
    if n > len(subjects):
        raise ValueError(f"cannot choose {n} ears of different subjects among {len(subjects)} subjects")
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(subjects), n, replace=False)
    out = []
    for i in picked:
        own = [e for e in names if e.rsplit("_", 1)[0] == subjects[i]]
        out.append(own[int(rng.integers(len(own)))])
    return out


def perturbation_variant(kind: str, rms: float, seed: int) -> str:
    """Name of a perturbed mesh, e.g. along_050_s0 for 0.5 mm along the contours with seed 0."""
    if kind not in PERTURBATION_KINDS:
        raise ValueError(f"kind must be one of {PERTURBATION_KINDS}")
    return f"{kind}_{int(round(rms * 100)):03d}_s{seed}"


def parse_perturbation_variant(name: str) -> tuple[str, float, int]:
    kind, rms, seed = name.split("_")
    return kind, int(rms) / 100.0, int(seed[1:])


def perturbation_variants() -> list[str]:
    return [perturbation_variant(k, r, s) for k in PERTURBATION_KINDS for r in PERTURBATION_RMS_MM
            for s in PERTURBATION_SEEDS]
