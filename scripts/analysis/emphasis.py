"""Where the parts of the estimator err and what each contributes (exploratory, post hoc, not registered).

    python scripts/analysis/emphasis.py [--out RUNS_DIR/analysis/emphasis.json]
        [--main RUNS_DIR/analysis/main.json] [--chunk 500]

The questions were asked after the results were known. Every number written here is therefore exploratory and
post hoc: no registered rule applies to it, and the intervals, although they use the registered subject
bootstrap (pinna205.metric: 10,000 resamples, seed 0, percentile, the subject as unit), are not corrected for
multiple comparisons unless stated. Differences are new minus base (negative: the new system is better).
  (a) Per contour, the mean distance and its components along and across the true contour of the shape-model
      fit (stage A in the code), the surface line, the image line, the crop-pose stage of the image line (the
      merge of its four crop-frame view groups) and the fused estimator, assembled as for Table I
      (scripts/analysis/main_results.py: the resampling policy chosen per fold on the other folds); of every
      member of the surface line as predicted (snapshot-averaged weights, projected, no resampling), with the
      mean and the range over the seeds of each family; and of every view group of the image line from its raw
      out-of-fold output (decoded, lifted to 3D and moved back to the canonical frame, but neither projected
      onto the surface, nor resampled, nor merged). The view groups are compared with each other, not with the
      members, which are projected; as a check, every view group is also scored after projection onto the
      surface (two rounds of snapping, no resampling, as for the members).
  (b) The paired change from the shape-model fit to the fused estimator, and to each line, and from each line
      to the fused estimator, per component (distance, along, across) and per contour: means, the difference
      with its 95 % interval, and the change relative to the base with the interval of the same resamples.
  (c) Per landmark, the surface line minus the image line, paired on subjects, with the registered interval
      (the bootstrap of pinna205.metric applied to every landmark with the same resamples, in chunks); the
      landmarks whose interval excludes 0, per contour and per side, also after a Benjamini-Hochberg
      correction at 5 % on the bootstrap p-values; the largest differences; the per-contour differences; the
      correlation of the two lines over landmarks, ears and subjects and the cosine of their error vectors;
      and four selections scored against the fused estimator: the better line per landmark over all ears and
      the better line per ear (oracles: they read the labels of the ears they are scored on), the better line
      per landmark chosen on the other folds (not an oracle), and the plain midpoint of the two lines.
  (d) Per contour, the best and the worst view group and surface family, and their spread.
Reads RUNS_DIR; labels come from the ear cache; writes RUNS_DIR/analysis/emphasis.json. --main names the result
file of main_results.py; when it exists, the systems, members, families and the raw output of the single-view
group are checked against it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import contours, folds, metric, report
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

STATUS = ("exploratory, post hoc, not registered: asked after the results were known; the intervals use the "
          "registered subject bootstrap, but no adoption rule applies, and the per-landmark intervals are not "
          "corrected for multiple comparisons unless stated")
SYSTEMS = {"stage_a": "shape-model fit (stage A in the code)", "surface": "surface line", "image": "image line",
           "image_first_stage": "crop-pose stage of the image line: merge of its four crop-frame view groups",
           "fused": "fused estimator"}
STEPS = {"shape_model_fit_to_fused": ("stage_a", "fused"), "shape_model_fit_to_surface": ("stage_a", "surface"),
         "shape_model_fit_to_image": ("stage_a", "image"), "surface_to_fused": ("surface", "fused"),
         "image_to_fused": ("image", "fused")}
COMPONENTS = ("distance", "along", "across")
KEYS = {"distance": "mean_mm", "along": "along_mm", "across": "across_mm"}
STAGES = {"crop": "crop-pose stage", "canonical": "canonical-pose stage"}
LEVEL = 0.95
FDR_Q = 0.05
CHUNK = 500
N_LARGEST = 10
CHECK_TOL_MM = 6e-5          # main.json holds four decimals
GROUP_TOL_MM = 1e-4          # results.json of the image line was written where the networks were trained


# ----------------------------------------------------------------------------------------------- pure functions
def regions() -> dict[str, slice]:
    """The landmarks of every contour, and of all contours together ("all")."""
    return {"all": slice(0, SCHEMA.n_landmarks), **{c.name: slice(c.start, c.stop) for c in SCHEMA.contours}}


def components(X, G) -> dict[str, np.ndarray]:
    """Distance of every landmark of every ear and its components along and across the true contour, (n, L)."""
    along, across = metric.along_across(X, G)
    return {"distance": metric.distances(X, G), "along": along, "across": across}


def ear_values(comp: dict) -> dict:
    """{region: {component: mean over the landmarks of the region, one value per ear}}."""
    return {r: {k: v[:, s].mean(axis=1) for k, v in comp.items()} for r, s in regions().items()}


def region_summary(comp: dict) -> dict:
    """{region: {mean_mm, along_mm, across_mm}}: means over the ears and the landmarks of the region."""
    return {r: {KEYS[k]: float(v[:, s].mean()) for k, v in comp.items()} for r, s in regions().items()}


def subject_rows(values, ears) -> tuple[list[str], np.ndarray]:
    """metric.subject_means for an array whose first axis runs over `ears`: the mean of the rows of every
    subject, subjects sorted by number."""
    values = np.asarray(values, float)
    subj = [e.rsplit("_", 1)[0] for e in ears]
    names = sorted(set(subj), key=lambda s: int(s[2:]))
    return names, np.stack([values[[i for i, s in enumerate(subj) if s == n]].mean(axis=0) for n in names])


def resample_means(values, n_boot: int = metric.N_BOOT, seed: int = metric.SEED, chunk: int = CHUNK) -> np.ndarray:
    """Means of `values` (one row per subject, any further axes) over the subject resamples of metric.bootstrap:
    the same generator, seed and draws, so that column j yields the interval that metric.bootstrap gives for
    values[:, j]. The means are formed `chunk` resamples at a time, so that at most chunk x rows x columns
    values are held at once. Returns (n_boot, ...)."""
    v = np.asarray(values, float)
    n = len(v)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    out = np.empty((n_boot,) + v.shape[1:])
    for b in range(0, n_boot, chunk):
        out[b:b + chunk] = v[idx[b:b + chunk]].mean(axis=1)
    return out


def percentile_interval(means, level: float = LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval over the resamples (axis 0), as metric.bootstrap computes it."""
    lo, hi = np.percentile(np.asarray(means, float), [50 * (1 - level), 50 * (1 + level)], axis=0)
    return lo, hi


def bootstrap_p(means) -> np.ndarray:
    """Two-sided bootstrap p-value of a zero mean, per column: twice the smaller share of the resample means on
    either side of 0, counted as (k + 1) / (n + 1) so that it is never 0 (the percentile interval of level
    1 - p then just reaches 0)."""
    m = np.asarray(means, float)
    n = len(m)
    below = ((m <= 0).sum(axis=0) + 1) / (n + 1)
    above = ((m >= 0).sum(axis=0) + 1) / (n + 1)
    return np.minimum(1.0, 2.0 * np.minimum(below, above))


def benjamini_hochberg(p, q: float = FDR_Q) -> np.ndarray:
    """Discoveries of the Benjamini-Hochberg step-up procedure at false discovery rate q: every hypothesis
    whose p-value is at most that of the largest rank k with p_(k) <= k q / m."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    passed = p[order] <= q * np.arange(1, m + 1) / m
    out = np.zeros(m, bool)
    if passed.any():
        out[order[:np.flatnonzero(passed)[-1] + 1]] = True
    return out


def relative_change(base, new, level: float = LEVEL, n_boot: int = metric.N_BOOT,
                    seed: int = metric.SEED) -> tuple[float, tuple[float, float]]:
    """(mean(new) - mean(base)) / mean(base) of paired subject values, and its percentile interval over the
    resamples of metric.bootstrap (the same subjects resampled for both)."""
    base, new = np.asarray(base, float), np.asarray(new, float)
    means = resample_means(np.stack([base, new], axis=1), n_boot, seed)
    rel = (means[:, 1] - means[:, 0]) / means[:, 0]
    lo, hi = percentile_interval(rel, level)
    return float((new.mean() - base.mean()) / base.mean()), (float(lo), float(hi))


def choose(X1, X2, take_first) -> np.ndarray:
    """Points of X1 where `take_first` (broadcast over ears and landmarks) is True, else of X2."""
    X1, X2 = np.asarray(X1, float), np.asarray(X2, float)
    t = np.broadcast_to(np.asarray(take_first, bool), X1.shape[:2])
    return np.where(t[..., None], X1, X2)


def oracle_choices(d1, d2) -> dict[str, np.ndarray]:
    """Choices between two systems that read the labels, from their distances d1, d2 (ears, landmarks): per
    landmark, the system with the lower mean over all ears, (1, L); per ear, the system with the lower mean over
    all landmarks, (n, 1). True picks the first system; a tie picks the first."""
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    return {"per_landmark": (d1.mean(axis=0) <= d2.mean(axis=0))[None, :],
            "per_ear": (d1.mean(axis=1) <= d2.mean(axis=1))[:, None]}


def choice_out_of_fold(d1, d2, fold) -> np.ndarray:
    """Per landmark and for the ears of fold k, the system with the lower mean distance over the ears of the
    other folds (the labels of fold k are not used for its choice); (n, L), True picks the first system."""
    d1, d2, fold = np.asarray(d1, float), np.asarray(d2, float), np.asarray(fold)
    out = np.empty(d1.shape, bool)
    for k in np.unique(fold):
        other = fold != k
        out[fold == k] = d1[other].mean(axis=0) <= d2[other].mean(axis=0)
    return out


def error_cosine(X1, X2, G) -> dict[str, float]:
    """Cosine between the stacked error vectors of two systems over all ears and landmarks (an uncentred
    correlation: 1 when the two err identically, so that their average gains nothing; 0 when the errors are
    orthogonal): of the full error vector, of its signed component along the true contour and of the remainder
    across it. NaN when one of the two has no error in that component."""
    G = np.asarray(G, float)
    T = SCHEMA.tangents(G)
    r1, r2 = np.asarray(X1, float) - G, np.asarray(X2, float) - G
    a1, a2 = np.sum(r1 * T, axis=-1), np.sum(r2 * T, axis=-1)
    p1, p2 = r1 - a1[..., None] * T, r2 - a2[..., None] * T

    def cos(u, v) -> float:
        den = np.sqrt(np.sum(u * u) * np.sum(v * v))
        return float(np.sum(u * v) / den) if den > 0 else float("nan")
    return {"error_vector": cos(r1, r2), "along": cos(a1, a2), "across": cos(p1, p2)}


def arc_from_upper_end(points) -> np.ndarray:
    """Relative arc length (0 to 1) of the points of one contour along its polyline, from its upper end (the
    end with the larger z in the canonical frame), as on the x axis of the error profiles of the paper."""
    p = np.asarray(points, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    s = s / s[-1]
    return 1.0 - s if p[-1, 2] > p[0, 2] else s


def best_and_worst(values: dict) -> dict:
    """Best (lowest) and worst of {name: error in mm}, their spread, and the names from best to worst."""
    order = sorted(values, key=lambda k: (values[k], k))
    return {"best": order[0], "best_mm": float(values[order[0]]), "worst": order[-1],
            "worst_mm": float(values[order[-1]]), "spread_mm": float(values[order[-1]] - values[order[0]]),
            "order": order}


# ----------------------------------------------------------------------------------------------- assembly
def analysis_module(name: str):
    """scripts/analysis/<name>.py, loaded from its file (sys.path unchanged)."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p205_analysis_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module            # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def paired_change(base_err, new_err, names) -> dict:
    """report.paired_report of per-ear values (new minus base, on subjects), without the adoption flag (no
    registered rule applies here), with the relative change and its interval."""
    p = report.paired_report(base_err, new_err, names)
    _, b = metric.subject_means(base_err, names)
    _, n = metric.subject_means(new_err, names)
    rel, ci = relative_change(b, n)
    if abs(rel - p["relative"]) > 1e-12:
        raise AssertionError("relative change differs from metric.paired")
    keep = ("base_mean_mm", "new_mean_mm", "mean_diff_mm", "ci95_mm", "relative", "subjects_improved", "subjects",
            "folds_improved", "folds")
    return {**{k: p[k] for k in keep}, "relative_ci95": list(ci)}


def family_summary(rows: list[dict]) -> dict:
    """{region: {mean_mm, mean_min_mm, mean_max_mm, along_mm, ...}}: mean and range over the seeds."""
    out = {}
    for r in rows[0]:
        out[r] = {}
        for key in KEYS.values():
            v = np.array([row[r][key] for row in rows])
            out[r].update({key: float(v.mean()), key.replace("_mm", "_min_mm"): float(v.min()),
                           key.replace("_mm", "_max_mm"): float(v.max())})
    return out


def check_against_main(path: Path, systems: dict, members: dict, families: dict, groups: dict) -> dict:
    """Largest absolute difference to the result file of main_results.py, which holds four decimals: the
    systems, members and families, and the raw output of the single-view group (its unrefined mean)."""
    doc = json.loads(path.read_text())
    diffs = []
    sv = doc["systems"]["single_view"]
    diffs.append(abs(groups[sv["group"]]["regions"]["all"]["mean_mm"] - sv["unrefined_mean_mm"]))
    for k, s in systems.items():
        ref = doc["systems"][k]
        diffs += [abs(s["regions"]["all"][key] - ref[key]) for key in KEYS.values()]
        diffs += [abs(s["regions"][c][key] - ref["contours"][c][key]) for c in SCHEMA.names for key in KEYS.values()]
    diffs += [abs(m["regions"]["all"]["mean_mm"] - doc["members"][name]["mean_mm"]) for name, m in members.items()]
    diffs += [abs(m["regions"]["all"][key] - doc["members"][name][key])
              for name, m in members.items() for key in ("along_mm", "across_mm")]
    for name, f in families.items():
        r = f["regions"]["all"]
        ref = doc["families"][name]
        diffs += [abs(r["mean_mm"] - ref["mean_mm"]), abs(r["mean_min_mm"] - ref["min_mm"]),
                  abs(r["mean_max_mm"] - ref["max_mm"])]
    worst = float(max(diffs))
    if worst > CHECK_TOL_MM:
        raise SystemExit(f"{path}: differs from this analysis by {worst:.2e} mm")
    return {"file": report.rel_path(path), "values": len(diffs), "max_abs_diff_mm": f"{worst:.1e}",
            "tolerance_mm": f"{CHECK_TOL_MM:.1e}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "emphasis.json")
    ap.add_argument("--main", type=Path, default=RUNS_DIR / "analysis" / "main.json",
                    help="result file of main_results.py to check against, when it exists")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="resamples per chunk of the per-landmark bootstrap")
    a = ap.parse_args()
    from pinna205.deep import registry
    from pinna205.image.train import load_groups
    mr = analysis_module("main_results")

    names, G = report.benchmark_labels()
    fold = np.array([folds.fold_of_ear(n) for n in names])
    inputs: dict[str, Path] = {}

    # (a) the systems of Table I, assembled as there
    points, policy = {}, {}
    for key, files in (("stage_a", {p: RUNS_DIR / "stage_a" / "default" / f"oof_{p}.npz" for p in mr.POLICIES}),
                       ("surface", {p: RUNS_DIR / "surface" / "ensemble" / f"oof_{p}.npz" for p in mr.POLICIES}),
                       ("image", {p: RUNS_DIR / "image" / "combined" / mr.IMAGE_COMBINED[p] / "oof.npz"
                                  for p in mr.POLICIES})):
        inputs.update({f"{key}_{p}": f for p, f in files.items()})
        points[key], choice = mr.by_policy_from_files(files, names, G)
        policy[key] = {str(k): c["policy"] for k, c in choice.items()}
    for key, f in (("image_first_stage", RUNS_DIR / "image" / "combined" / "first" / "oof.npz"),
                   ("fused", RUNS_DIR / "assembly" / "oof.npz")):
        inputs[key] = f
        points[key] = report.load_oof(f, names)
        policy[key] = "as in the file (Table I)"
    comp = {k: components(X, G) for k, X in points.items()}
    systems = {k: {"label": SYSTEMS[k], "policy_per_fold": policy[k], "regions": region_summary(comp[k])}
               for k in SYSTEMS}
    for k, s in systems.items():
        r = s["regions"]
        print(f"  {k:<18} {r['all']['mean_mm']:.4f} mm (along {r['all']['along_mm']:.4f}, across "
              f"{r['all']['across_mm']:.4f}); " + ", ".join(f"{c} {r[c]['mean_mm']:.3f}" for c in SCHEMA.names),
              flush=True)

    # (a) members of the surface line as predicted, and their families
    members, by_family = {}, {}
    for m in registry.members():
        d = registry.member_dir(m)
        inputs[f"member_{m}"] = d / "oof.npz"
        family = json.loads((d / "member.json").read_text())["family"]
        X = report.load_oof(d / "oof.npz", names)
        members[m] = {"family": family, "regions": region_summary(components(X, G))}
        by_family.setdefault(family, []).append(m)
    families = {f: {"members": ms, "regions": family_summary([members[m]["regions"] for m in ms])}
                for f, ms in by_family.items()}

    # (a) view groups of the image line, raw out-of-fold outputs
    cfg = load_groups()
    first_stage = list(cfg["combine"]["first_stage"])
    meshes = EarSet(ears=names)
    groups = {}
    for g, spec in cfg["groups"].items():
        gdir = RUNS_DIR / "image" / g
        for f in sorted(gdir.glob("oof_f*.npz")):
            inputs[f"group_{g}_{f.stem}"] = f
        if (spec["pose"] == "crop") != (g in first_stage):
            raise SystemExit(f"{g}: pose {spec['pose']} does not match the first stage {first_stage}")
        X = report.load_group_oof(gdir, names)
        projected = np.stack([contours.refine(x, meshes[i].mesh, None) for i, x in enumerate(X)])
        groups[g] = {"stage": STAGES[spec["pose"]], "pose": spec["pose"],
                     "arch": spec.get("arch", cfg["defaults"]["arch"]), "view_deg": list(spec["view"]),
                     "regions": region_summary(components(X, G)),
                     "regions_projected": region_summary(components(projected, G))}
        print(f"  view group {g:<26} raw {groups[g]['regions']['all']['mean_mm']:.4f} mm, projected "
              f"{groups[g]['regions_projected']['all']['mean_mm']:.4f} mm", flush=True)
    combined = RUNS_DIR / "image" / "combined" / "all" / "results.json"
    inputs["image_combined_all_results"] = combined
    before = json.loads(combined.read_text())
    if list(before["groups"]) != list(groups):
        raise SystemExit(f"{combined}: groups {before['groups']} differ from configs/image_groups.json")
    group_check = max(abs(groups[g]["regions"]["all"]["mean_mm"] - v)
                      for g, v in before["group_error_before_combination_mm"].items())
    if group_check > GROUP_TOL_MM:
        raise SystemExit(f"raw view groups differ from {combined} by {group_check:.2e} mm")

    # (b) paired changes per component and contour
    ears_v = {k: ear_values(c) for k, c in comp.items()}
    change = {}
    for step, (b, n) in STEPS.items():
        change[step] = {"base": b, "new": n, **{
            k: {r: paired_change(ears_v[b][r][k], ears_v[n][r][k], names) for r in regions()} for k in COMPONENTS}}
    for k in COMPONENTS:
        p = change["shape_model_fit_to_fused"][k]["all"]
        print(f"  shape-model fit to fused, {k:<8} {p['mean_diff_mm']:+.4f} mm [{p['ci95_mm'][0]:+.4f}, "
              f"{p['ci95_mm'][1]:+.4f}], {100 * p['relative']:+.1f} % [{100 * p['relative_ci95'][0]:+.1f}, "
              f"{100 * p['relative_ci95'][1]:+.1f}]", flush=True)

    # (c) per landmark: surface line minus image line, paired on subjects
    dS, dI = comp["surface"]["distance"], comp["image"]["distance"]
    _, D = subject_rows(dS - dI, names)
    means = resample_means(D, chunk=a.chunk)
    lo, hi = percentile_interval(means)
    pval = bootstrap_p(means)
    fdr = benjamini_hochberg(pval)
    diff = D.mean(axis=0)
    check_boot = max(max(abs(x - y) for x, y in zip(metric.bootstrap(D[:, j]), (lo[j], hi[j])))
                     for j in range(SCHEMA.n_landmarks))
    if check_boot > 1e-10:
        raise SystemExit(f"chunked bootstrap differs from metric.bootstrap by {check_boot:.2e} mm")
    surface_better, image_better = hi < 0, lo > 0
    cid = SCHEMA.contour_ids()
    shape = G.mean(axis=0)
    arc = np.empty(SCHEMA.n_landmarks)
    for c in SCHEMA.contours:
        arc[c.start:c.stop] = arc_from_upper_end(shape[c.start:c.stop])

    def counts(mask_s, mask_i) -> dict:
        out = {}
        for r, s in regions().items():
            n_s, n_i = int(mask_s[s].sum()), int(mask_i[s].sum())
            out[r] = {"surface_better": n_s, "image_better": n_i, "total": n_s + n_i, "landmarks": s.stop - s.start}
        out["surface_better_landmarks"] = (np.flatnonzero(mask_s) + 1).tolist()
        out["image_better_landmarks"] = (np.flatnonzero(mask_i) + 1).tolist()
        return out

    def row(j: int) -> dict:
        c = SCHEMA.contours[cid[j]]
        return {"number": j + 1, "index": j, "contour": c.name, "position": j - c.start,
                "relative_arc_length": float(arc[j]), "diff_mm": float(diff[j]),
                "ci95_mm": [float(lo[j]), float(hi[j])], "p_bootstrap": float(pval[j]), "fdr_discovery": bool(fdr[j]),
                "surface_mm": float(dS[:, j].mean()), "image_mm": float(dI[:, j].mean())}
    largest = [row(j) for j in np.argsort(-np.abs(diff), kind="stable")[:N_LARGEST]]
    by_contour = {k: {r: paired_change(ears_v["image"][r][k], ears_v["surface"][r][k], names) for r in regions()}
                  for k in COMPONENTS}
    _, sS = metric.subject_means(dS.mean(axis=1), names)
    _, sI = metric.subject_means(dI.mean(axis=1), names)
    correlation = {"per_landmark": float(np.corrcoef(dS.mean(axis=0), dI.mean(axis=0))[0, 1]),
                   "per_ear": float(np.corrcoef(dS.mean(axis=1), dI.mean(axis=1))[0, 1]),
                   "per_subject": float(np.corrcoef(sS, sI)[0, 1]),
                   "per_landmark_and_ear": float(np.corrcoef(dS.ravel(), dI.ravel())[0, 1]),
                   "error_vector_cosine": error_cosine(points["surface"], points["image"], G)}
    n_sig = int(surface_better.sum() + image_better.sum())
    print(f"  surface minus image per landmark: interval excludes 0 at {n_sig} of {SCHEMA.n_landmarks} landmarks "
          f"({int(surface_better.sum())} surface better, {int(image_better.sum())} image better; "
          f"{int(fdr.sum())} after Benjamini-Hochberg); correlation over landmarks {correlation['per_landmark']:.4f}, "
          f"over ears {correlation['per_ear']:.4f}", flush=True)

    # (c) selections between the two lines, against the fused estimator
    e_fused = metric.ear_errors(points["fused"], G)
    oracle = oracle_choices(dS, dI)
    cv = choice_out_of_fold(dS, dI, fold)
    selections = {}
    for key, take, about in (
            ("oracle_per_landmark", oracle["per_landmark"],
             "oracle that reads the labels: for every landmark, the line with the lower mean distance over all 110 "
             "ears, scored on the same ears"),
            ("oracle_per_ear", oracle["per_ear"],
             "oracle that reads the labels: for every ear, the line with the lower mean distance over its 205 "
             "landmarks"),
            ("per_landmark_choice_out_of_fold", cv,
             "not an oracle: for the ears of fold k, per landmark the line with the lower mean distance over the "
             "ears of the other folds"),
            ("midpoint", None, "not an oracle: the average (S + I) / 2 of the two lines, without post-processing")):
        X = 0.5 * (points["surface"] + points["image"]) if take is None else choose(points["surface"],
                                                                                    points["image"], take)
        e = metric.ear_errors(X, G)
        selections[key] = {"about": about, "mean_mm": float(e.mean()),
                           "vs_fused": paired_change(e_fused, e, names)}
        if take is not None:
            t = np.broadcast_to(np.asarray(take, bool), dS.shape)
            selections[key]["share_from_surface"] = {r: float(t[:, s].mean()) for r, s in regions().items()
                                                     if np.shape(take)[1] > 1 or r == "all"}
        print(f"  {key:<32} {e.mean():.4f} mm (fused {e_fused.mean():.4f})", flush=True)

    # (d) best and worst parts per contour
    parts = {r: {"view_groups": best_and_worst({g: v["regions"][r]["mean_mm"] for g, v in groups.items()}),
                 "view_groups_projected": best_and_worst({g: v["regions_projected"][r]["mean_mm"]
                                                          for g, v in groups.items()}),
                 "surface_families": best_and_worst({f: v["regions"][r]["mean_mm"] for f, v in families.items()}),
                 "surface_members": best_and_worst({m: v["regions"][r]["mean_mm"] for m, v in members.items()})}
             for r in regions()}
    for r, v in parts.items():
        v["view_groups_projected"]["same_best_and_worst_as_raw"] = bool(
            (v["view_groups_projected"]["best"], v["view_groups_projected"]["worst"])
            == (v["view_groups"]["best"], v["view_groups"]["worst"]))
    for c in SCHEMA.names:
        v, f = parts[c]["view_groups"], parts[c]["surface_families"]
        print(f"  {c:<18} view groups {v['best']} {v['best_mm']:.3f} to {v['worst']} {v['worst_mm']:.3f}; "
              f"families {f['best']} {f['best_mm']:.3f} to {f['worst']} {f['worst_mm']:.3f}", flush=True)

    checks = {"about": "largest absolute differences, as text so that the rounding of this file keeps them",
              "view_groups_vs_combined_results_max_abs_diff_mm": f"{group_check:.1e}",
              "view_groups_vs_combined_results_about": "image/combined/all/results.json (its "
                                                       "group_error_before_combination_mm) was written on the machine "
                                                       f"that trained the networks; tolerance {GROUP_TOL_MM} mm",
              "landmark_bootstrap_vs_metric_bootstrap_max_abs_diff_mm": f"{check_boot:.1e}"}
    if a.main.exists():
        inputs["main_results"] = a.main
        checks["main_results"] = check_against_main(a.main, systems, members, families, groups)
    else:
        checks["main_results"] = f"not checked: {report.rel_path(a.main)} does not exist"

    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "status": STATUS,
           "ears": len(names), "subjects": len({n.rsplit("_", 1)[0] for n in names}), "folds": folds.n_folds(),
           "landmarks": SCHEMA.n_landmarks,
           "statistics": {"unit": "subject (mean of its two ears)", "n_boot": metric.N_BOOT, "seed": metric.SEED,
                          "level": LEVEL, "interval": "percentile",
                          "difference": "new minus base; negative: new better",
                          "relative": "(mean new - mean base) / mean base over subjects; interval over the same "
                                      "resamples", "chunk": a.chunk},
           "contours": [{"name": c.name, "start": c.start, "stop": c.stop, "size": c.size, "anchors": list(c.anchors)}
                        for c in SCHEMA.contours],
           "systems": systems,
           "surface_members": {"about": "members as predicted: snapshot-averaged weights, projected onto the surface, "
                                        "no resampling (as in Table I); families: mean and range over the seeds",
                               "members": members, "families": families},
           "view_groups": {"about": "raw out-of-fold output of every view group, merged over its per-fold files: "
                                    "decoded, lifted to 3D and moved back to the canonical frame, but not projected "
                                    "onto the surface, not resampled and not merged with other groups; comparable "
                                    "with each other, not with the members. regions_projected: the same output "
                                    "projected onto the surface (contours.refine without resampling), a check only",
                           "first_stage": first_stage, "groups": groups},
           "change": {"about": "paired changes of the per-ear means over the landmarks of each region; new minus "
                               "base on subjects; component distance: the Euclidean distance; along and across: "
                               "the two components of the error vector with respect to the true contour",
                      **change},
           "lines_per_landmark": {
               "about": "surface line minus image line, distance per landmark, paired on subjects (mean of the two "
                        "ears); negative: the surface line is better. Intervals: the registered bootstrap applied to "
                        "every landmark with the same resamples, not corrected for the 205 comparisons. number: "
                        "1-based as published; index: 0-based; position: 0-based within the contour",
               "number": list(range(1, SCHEMA.n_landmarks + 1)), "contour": [SCHEMA.contours[i].name for i in cid],
               "relative_arc_length": arc.tolist(),
               "relative_arc_length_about": "on the mean label shape, from the upper end (the end with the larger z) "
                                            "at 0 to the lower end at 1, per contour",
               "diff_mm": diff.tolist(), "ci95_lo_mm": lo.tolist(), "ci95_hi_mm": hi.tolist(),
               "p_bootstrap": pval.tolist(), "surface_mm": dS.mean(axis=0).tolist(),
               "image_mm": dI.mean(axis=0).tolist(),
               "interval_excludes_zero": counts(surface_better, image_better),
               "expected_by_chance": {"landmarks": SCHEMA.n_landmarks * (1 - LEVEL),
                                      "about": "expected number of intervals that exclude 0 when no landmark differs "
                                               "(each interval has level 95 %; the expectation does not depend on "
                                               "the correlation between landmarks)"},
               "fdr": {"rule": f"Benjamini-Hochberg at q = {FDR_Q} on the two-sided bootstrap p-values",
                       **counts(fdr & (diff < 0), fdr & (diff > 0))},
               "largest": largest, "per_contour": by_contour},
           "correlation": {"about": "surface line against image line; per_landmark: over the 205 means over the ears; "
                                    "per_ear, per_subject: over the mean distances; per_landmark_and_ear: over all "
                                    "110 x 205 distances; error_vector_cosine: uncentred correlation of the stacked "
                                    "error vectors (1: identical errors, which averaging cannot reduce)",
                           **correlation},
           "selections": {"about": "points taken from one of the two lines, or their midpoint, scored without "
                                   "post-processing; vs_fused: selection minus fused estimator on subjects "
                                   "(positive: the fused estimator is better)",
                          "fused_mm": float(e_fused.mean()), **selections},
           "parts_per_contour": {"about": "best (lowest mean distance) and worst view group (raw outputs, and "
                                          "projected as a check), surface family (mean over the seeds) and surface "
                                          "member, per contour", **parts},
           "checks": checks,
           "provenance": report.provenance_record("scripts/analysis/emphasis.py", inputs, status=STATUS)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
