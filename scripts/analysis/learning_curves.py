"""Learning curves (Fig. 4a of the paper): the out-of-fold error of the registered representatives trained on
nested shares of the training subjects, with fits reported as extrapolations.

    python scripts/analysis/learning_curves.py [--out RUNS_DIR/analysis/learning.json] [--no-fused]
        [--boot 10000]

Representatives (experiments/REGISTRY.md, Learning curves): stage A (RUNS_DIR/stage_a/lc<pct>_s<seed>, the
chosen policy; the whole training set is the deterministic default run), the scratch family of the surface
line (RUNS_DIR/surface/scratch_s<seed>_lc<pct>, snapshot-averaged weights, projected onto the surface without
resampling, as every member), and the image group resunet_crop_t0_p20 (RUNS_DIR/image/<group>_lc<pct>_s<seed>,
raw predictions projected onto the surface without resampling, so that the three lines end alike). The fused
curve fuses the two deep representatives of the same share and seed with pinna205.fusion.out_of_fold (weights
and policy from the training folds). Shares 25, 50 and 75 % are 11, 22 and 33 of the 44 training subjects of
a fold; three seeds draw the subsets and initialise the networks.

For every line: the error of every point (mean over ears, per-subject means, fold means), the mean and range
over the seeds per share, the fits a + b / N and a + b N^-c to the twelve points (N = training subjects), their
asymptote a and their value at larger N, with subject-bootstrap percentile intervals (the subjects are
resampled, every point recomputed and refitted), and the gain of the last step (75 to 100 %), paired on
subjects. The fits are extrapolations and are labelled as such. Reads RUNS_DIR; labels from the ear cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from pinna205 import contours, folds, fusion, metric, report
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

SHARES = (0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2)
GROUP = "resunet_crop_t0_p20"
FAMILY = "scratch"
EXTRAPOLATE_TO = (44, 88, 176, 440)        # training subjects
CHI = 1e-9


def pct(frac: float) -> int:
    return int(round(100 * frac))


def n_training_subjects(frac: float) -> int:
    train = folds.split(0)[0]
    subjects = sorted({e.rsplit("_", 1)[0] for e in train})
    return len(subjects) if frac >= 1.0 else max(1, round(frac * len(subjects)))


def stage_a_file(frac: float, seed: int) -> Path:
    d = RUNS_DIR / "stage_a" / ("default" if frac >= 1.0 else f"lc{pct(frac)}_s{seed}")
    return d / "oof_chosen.npz"


def surface_file(frac: float, seed: int) -> Path:
    name = f"{FAMILY}_s{seed}" + ("" if frac >= 1.0 else f"_lc{pct(frac)}")
    return RUNS_DIR / "surface" / name / "oof.npz"


def image_dir(frac: float, seed: int) -> Path:
    if frac >= 1.0:
        return RUNS_DIR / "image" / (GROUP if seed == 0 else f"{GROUP}_lc100_s{seed}")
    return RUNS_DIR / "image" / f"{GROUP}_lc{pct(frac)}_s{seed}"


def inverse(N, a, b):
    return a + b / N


def power(N, a, b, c):
    return a + b * N ** (-c)


def fit_curves(N, y) -> dict:
    """Least-squares fits a + b / N and a + b N^-c; parameters and values at EXTRAPOLATE_TO."""
    N, y = np.asarray(N, float), np.asarray(y, float)
    out = {}
    try:
        p1, _ = curve_fit(inverse, N, y, p0=(y.min(), 10.0), bounds=((0, 0), (np.inf, np.inf)), maxfev=10000)
        out["inverse"] = {"a": float(p1[0]), "b": float(p1[1]),
                          "at_N": {str(n): float(inverse(n, *p1)) for n in EXTRAPOLATE_TO}}
    except RuntimeError:
        out["inverse"] = None
    try:
        p2, _ = curve_fit(power, N, y, p0=(0.5 * y.min(), 5.0, 0.7), bounds=((0, 0, 0.05), (np.inf, np.inf, 4.0)),
                          maxfev=20000)
        out["power"] = {"a": float(p2[0]), "b": float(p2[1]), "c": float(p2[2]),
                        "at_N": {str(n): float(power(n, *p2)) for n in EXTRAPOLATE_TO}}
    except RuntimeError:
        out["power"] = None
    return out


def summarise_line(points: dict, subjects: list[str], n_boot: int, seed: int = metric.SEED) -> dict:
    """points: {(frac, seed): per-subject errors (n_subjects,)}; the curve, fits and bootstrap intervals."""
    keys = sorted(points)
    E = np.stack([points[k] for k in keys])                     # (12, n_subjects)
    N = np.array([n_training_subjects(f) for f, _ in keys], float)
    mean = E.mean(axis=1)
    per_share = {}
    for f in SHARES:
        idx = [i for i, (ff, _) in enumerate(keys) if ff == f]
        v = mean[idx]
        per_share[str(pct(f))] = {"training_subjects": n_training_subjects(f), "training_ears": 2 * n_training_subjects(f),
                                  "seeds": [keys[i][1] for i in idx], "mean_mm": float(v.mean()),
                                  "min_mm": float(v.min()), "max_mm": float(v.max()),
                                  "points_mm": [float(x) for x in v]}
    fits = fit_curves(N, mean)
    # last step, paired on subjects and averaged over the seeds
    last = np.mean([points[(1.0, s)] - points[(0.75, s)] for s in SEEDS], axis=0)
    first_to_last = np.mean([points[(1.0, s)] - points[(0.25, s)] for s in SEEDS], axis=0)
    # subject bootstrap of the fits
    rng = np.random.default_rng(seed)
    n = E.shape[1]
    boot = {"inverse_a": [], "power_a": [], "power_c": []}
    boot.update({f"inverse_at_{k}": [] for k in EXTRAPOLATE_TO})
    boot.update({f"power_at_{k}": [] for k in EXTRAPOLATE_TO})
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = E[:, idx].mean(axis=1)
        f = fit_curves(N, m)
        if f["inverse"]:
            boot["inverse_a"].append(f["inverse"]["a"])
            for k in EXTRAPOLATE_TO:
                boot[f"inverse_at_{k}"].append(f["inverse"]["at_N"][str(k)])
        if f["power"]:
            boot["power_a"].append(f["power"]["a"])
            boot["power_c"].append(f["power"]["c"])
            for k in EXTRAPOLATE_TO:
                boot[f"power_at_{k}"].append(f["power"]["at_N"][str(k)])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items() if v}
    return {"points": {f"{pct(f)}_s{s}": {"training_subjects": int(n_training_subjects(f)), "seed": s,
                                           "mean_mm": float(points[(f, s)].mean()),
                                           "subject_mm": [float(x) for x in points[(f, s)]]}
                       for f, s in keys},
            "per_share": per_share, "fits": fits, "fit_ci95": ci, "bootstrap_resamples": n_boot,
            "last_step_75_to_100_mm": {"mean_diff_mm": float(last.mean()), "ci95_mm": list(metric.bootstrap(last)),
                                       "subjects_improved": int((last < 0).sum())},
            "first_to_last_25_to_100_mm": {"mean_diff_mm": float(first_to_last.mean()),
                                           "ci95_mm": list(metric.bootstrap(first_to_last))},
            "label": "fits are extrapolations beyond 44 training subjects"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "learning.json")
    ap.add_argument("--no-fused", action="store_true", help="skip the fused curve")
    ap.add_argument("--boot", type=int, default=metric.N_BOOT)
    a = ap.parse_args()

    es = EarSet()
    names, G = list(es.names), es.landmarks()
    by_name = {e.ear: e for e in es}
    label_of = lambda e: by_name[e].landmarks          # noqa: E731
    mesh_of = lambda e: by_name[e].mesh                # noqa: E731
    subjects = metric.subject_means(np.zeros(len(names)), names)[0]
    inputs: dict[str, Path] = {}
    snap = contours.Resampler()

    def subject_errors(X) -> np.ndarray:
        return metric.subject_means(metric.ear_errors(X, G), names)[1]

    lines: dict[str, dict] = {"stage_a": {}, "surface": {}, "image": {}, "fused": {}}
    raw_image, fold_means = {}, {k: {} for k in lines}
    kept = {k: {} for k in ("surface", "image")}
    f = np.array([folds.fold_of_ear(n) for n in names])
    for frac in SHARES:
        for seed in SEEDS:
            key = (frac, seed)
            tag = f"{pct(frac)}_s{seed}"
            p = stage_a_file(frac, seed)
            inputs[f"stage_a_{tag}"] = p
            X = report.load_oof(p, names)
            lines["stage_a"][key] = subject_errors(X)
            fold_means["stage_a"][tag] = {str(k): float(metric.ear_errors(X[f == k], G[f == k]).mean()) for k in range(folds.n_folds())}
            p = surface_file(frac, seed)
            inputs[f"surface_{tag}"] = p
            S = report.load_oof(p, names)
            lines["surface"][key] = subject_errors(S)
            fold_means["surface"][tag] = {str(k): float(metric.ear_errors(S[f == k], G[f == k]).mean()) for k in range(folds.n_folds())}
            d = image_dir(frac, seed)
            for q in sorted(d.glob("oof_f*.npz")):
                inputs[f"image_{tag}_{q.stem}"] = q
            raw = report.load_group_oof(d, names)
            I = np.stack([contours.refine(raw[i], mesh_of(n), snap) for i, n in enumerate(names)])
            raw_image[tag] = float(metric.ear_errors(raw, G).mean())
            lines["image"][key] = subject_errors(I)
            fold_means["image"][tag] = {str(k): float(metric.ear_errors(I[f == k], G[f == k]).mean()) for k in range(folds.n_folds())}
            kept["surface"][key], kept["image"][key] = S, I
            print(f"  share {pct(frac):>3} % seed {seed}: stage A {lines['stage_a'][key].mean():.4f}  surface "
                  f"{lines['surface'][key].mean():.4f}  image {lines['image'][key].mean():.4f} (raw {raw_image[tag]:.4f})",
                  flush=True)
    if not a.no_fused:
        for frac in SHARES:
            for seed in SEEDS:
                key, tag = (frac, seed), f"{pct(frac)}_s{seed}"
                X, rep = fusion.out_of_fold(kept["surface"][key], kept["image"][key], names, label_of, mesh_of)
                lines["fused"][key] = subject_errors(X)
                fold_means["fused"][tag] = {str(k): float(metric.ear_errors(X[f == k], G[f == k]).mean())
                                            for k in range(folds.n_folds())}
                fold_means["fused"][tag]["policy"] = {str(k): r["policy"] for k, r in rep.items()}
                print(f"  share {pct(frac):>3} % seed {seed}: fused {lines['fused'][key].mean():.4f}", flush=True)
    else:
        lines.pop("fused")
        fold_means.pop("fused")

    summary = {}
    for name, pts in lines.items():
        s = summarise_line(pts, subjects, a.boot)
        s["fold_means_mm"] = fold_means[name]
        if name == "image":
            s["unrefined_mean_mm"] = raw_image
        summary[name] = s
        fi, fp = s["fits"]["inverse"], s["fits"]["power"]
        print(f"  {name:<8} per share " + "  ".join(f"{k}%: {v['mean_mm']:.3f}" for k, v in s["per_share"].items())
              + f"; a + b/N: a {fi['a']:.3f} [{s['fit_ci95']['inverse_a'][0]:.3f}, {s['fit_ci95']['inverse_a'][1]:.3f}]"
              + (f"; a + b N^-c: a {fp['a']:.3f} c {fp['c']:.2f}" if fp else "")
              + f"; last step {s['last_step_75_to_100_mm']['mean_diff_mm']:+.4f} mm", flush=True)
    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "ears": len(names), "subjects": len(subjects),
           "shares": [pct(x) for x in SHARES], "seeds": list(SEEDS),
           "training_subjects": {str(pct(x)): n_training_subjects(x) for x in SHARES},
           "representatives": {"stage_a": "stage A, chosen policy", "surface": f"{FAMILY} family, snapshot average, "
                               "projected", "image": f"{GROUP}, projected (no resampling)", "fused":
                               "fusion of the two deep representatives, weights from the training folds"},
           "lines": summary, "extrapolate_to_training_subjects": list(EXTRAPOLATE_TO),
           "provenance": report.provenance_record("scripts/analysis/learning_curves.py", inputs)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
