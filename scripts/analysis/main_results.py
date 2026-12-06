"""Main results (Table 1 of the paper): every system of the benchmark scored on its out-of-fold predictions.

    python scripts/analysis/main_results.py [--out RUNS_DIR/analysis/main.json]
        [--prior CACHE/oof_prior_repaired.npz] [--prior-raw CACHE/oof_prior.npz]

Rows: the baseline ladder (mean shape, rigid template, rigid mean surface, each with the resampling policy
chosen per fold on the other folds, as for every system), the ASM and PointNet++-style baselines (policy chosen
inside their scripts), the single-view heatmap network (the group resunet_crop_t0_p20 alone, with the
post-processing of the other systems: policy chosen per fold on the other folds, projection onto the surface),
stage A with and without its corrector, the surface line, the image line and its first stage, the fused
estimator (directional weights) and its scalar control; every member of the surface line as predicted, with
the mean and the range over the seeds of each family. For every row: metric.summarize, the per-contour split
and the paired difference to stage A. Then the paired differences the text compares, the half widths of their
95 % intervals (the smallest paired difference the sample resolves), and the prior repair (ears replaced,
thresholds). Reads RUNS_DIR; labels come from the ear cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, io, metric, report
from pinna205.config import CACHE_DIR, RUNS_DIR
from pinna205.deep import registry
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

LADDER = ("mean_shape", "rigid_template", "rigid_mean")
POLICIES = ("none", "uniform", "learned")
SINGLE_VIEW = "resunet_crop_t0_p20"
IMAGE_COMBINED = {"none": "all", "uniform": "all_uniform", "learned": "all_learned"}


def by_policy_from_files(files: dict, names, G) -> tuple[np.ndarray, dict]:
    """Points assembled from {policy: file} with the policy chosen per fold on the other folds."""
    points = {p: report.load_oof(f, names) for p, f in files.items()}
    errors = {p: metric.ear_errors(X, G) for p, X in points.items()}
    choice = report.choose_policy_per_fold(errors, names)
    return report.assemble_by_policy(points, choice, names), choice


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "main.json")
    ap.add_argument("--prior", type=Path, default=CACHE_DIR / "oof_prior_repaired.npz")
    ap.add_argument("--prior-raw", type=Path, default=CACHE_DIR / "oof_prior.npz")
    a = ap.parse_args()

    es = EarSet()
    names, G = list(es.names), es.landmarks()
    by_name = {e.ear: e for e in es}
    inputs: dict[str, Path] = {}
    systems: dict[str, dict] = {}
    points: dict[str, np.ndarray] = {}

    def add(key: str, X, **extra) -> None:
        points[key] = np.asarray(X, float)
        s = report.system_stats(points[key], G, names)
        for k in ("per_landmark_mm", "per_landmark_along_mm", "per_landmark_across_mm"):
            s.pop(k)
        systems[key] = {**s, **extra}
        print(f"  {key:<24} {s['mean_mm']:.4f} mm  [{s['ci95_mm'][0]:.3f}, {s['ci95_mm'][1]:.3f}]", flush=True)

    # baseline ladder: the policy of every row chosen per fold on the other folds
    ladder = RUNS_DIR / "baselines" / "ladder"
    for row in LADDER:
        files = {p: ladder / f"{row}_refined_{p}.npz" for p in POLICIES}
        inputs.update({f"ladder_{row}_{p}": f for p, f in files.items()})
        X, choice = by_policy_from_files(files, names, G)
        raw = report.load_oof(ladder / f"{row}.npz", names)
        inputs[f"ladder_{row}_raw"] = ladder / f"{row}.npz"
        add(row, X, policy_choice=choice, unrefined_mean_mm=float(metric.ear_errors(raw, G).mean()))

    # ASM and PointNet++-style regression: their scripts chose the policy inside the training folds
    for key, sub in (("asm", "asm"), ("pointnet", "pointnet")):
        d = RUNS_DIR / "baselines" / sub / "default"
        inputs[key] = d / "oof.npz"
        res = json.loads((d / "results.json").read_text())
        add(key, report.load_oof(d / "oof.npz", names), policy_choice=res.get("choice_per_fold"),
            unrefined_mean_mm=float(res["summary_raw"]["mean_mm"]) if "summary_raw" in res else None,
            settings_per_fold={k: v.get("model", {}).get("config") for k, v in res.get("folds", {}).items()}
            if key == "asm" else None,
            train_loss_last_mm={k: v["loss_mm"][-1] for k, v in res.get("folds", {}).items()}
            if key == "pointnet" else None)

    # single-view heatmap network: the group alone, with the post-processing of the other systems
    gdir = RUNS_DIR / "image" / SINGLE_VIEW
    for f in sorted(gdir.glob("oof_f*.npz")):
        inputs[f"single_view_{f.stem}"] = f
    raw = report.load_group_oof(gdir, names)
    refined = report.refine_by_policy(raw, names, lambda e: by_name[e].mesh)
    choice = report.choose_policy_per_fold({p: metric.ear_errors(X, G) for p, X in refined.items()}, names)
    add("single_view", report.assemble_by_policy(refined, choice, names), policy_choice=choice,
        unrefined_mean_mm=float(metric.ear_errors(raw, G).mean()), group=SINGLE_VIEW)

    # stage A (chosen policy), and without the corrector under the same policy
    sa = RUNS_DIR / "stage_a" / "default"
    files = {p: sa / f"oof_{p}.npz" for p in POLICIES}
    inputs.update({f"stage_a_{p}": f for p, f in files.items()})
    X, choice = by_policy_from_files(files, names, G)
    inputs["stage_a_chosen"] = sa / "oof_chosen.npz"
    chosen_file = report.load_oof(sa / "oof_chosen.npz", names)
    add("stage_a", X, policy_choice=choice, equals_oof_chosen=bool(np.allclose(X, chosen_file)))
    unc = {p: sa / f"oof_{p}_uncorrected.npz" for p in POLICIES}
    inputs.update({f"stage_a_{p}_uncorrected": f for p, f in unc.items()})
    pts = {p: report.load_oof(f, names) for p, f in unc.items()}
    add("stage_a_uncorrected", report.assemble_by_policy(pts, choice, names), policy_choice=choice)

    # surface line, image line, first stage of the image line
    files = {p: RUNS_DIR / "surface" / "ensemble" / f"oof_{p}.npz" for p in POLICIES}
    inputs.update({f"surface_{p}": f for p, f in files.items()})
    X, choice = by_policy_from_files(files, names, G)
    add("surface", X, policy_choice=choice)
    files = {p: RUNS_DIR / "image" / "combined" / IMAGE_COMBINED[p] / "oof.npz" for p in POLICIES}
    inputs.update({f"image_{p}": f for p, f in files.items()})
    X, choice = by_policy_from_files(files, names, G)
    adopted = RUNS_DIR / "image" / "combined" / "adopted" / "oof.npz"
    inputs["image_adopted"] = adopted
    add("image", X, policy_choice=choice,
        equals_adopted=bool(np.allclose(X, report.load_oof(adopted, names))))
    first = RUNS_DIR / "image" / "combined" / "first" / "oof.npz"
    inputs["image_first_stage"] = first
    add("image_first_stage", report.load_oof(first, names))

    # fused estimator and its scalar control (policy chosen inside pinna205.fusion.out_of_fold)
    inputs["fused"] = RUNS_DIR / "assembly" / "oof.npz"
    inputs["fused_scalar"] = RUNS_DIR / "assembly" / "oof_scalar.npz"
    asm_doc = json.loads((RUNS_DIR / "assembly" / "assembly.json").read_text())
    add("fused", report.load_oof(inputs["fused"], names),
        policy_choice={k: v["policy"] for k, v in asm_doc["folds"]["directional"].items()},
        mean_weights={k: {"along": float(np.mean(v["wt"])), "across": float(np.mean(v["wb"]))}
                      for k, v in asm_doc["folds"]["directional"].items()})
    add("fused_scalar", report.load_oof(inputs["fused_scalar"], names),
        policy_choice={k: v["policy"] for k, v in asm_doc["folds"]["scalar"].items()},
        mean_weights={k: {"along": float(np.mean(v["wt"])), "across": float(np.mean(v["wb"]))}
                      for k, v in asm_doc["folds"]["scalar"].items()})

    # members of the surface line as predicted (snapshot-averaged weights, projected, no resampling)
    members, families = {}, {}
    for m in registry.members():
        f = registry.member_dir(m) / "oof.npz"
        inputs[f"member_{m}"] = f
        X = report.load_oof(f, names)
        e = metric.ear_errors(X, G)
        fam = json.loads((registry.member_dir(m) / "member.json").read_text())["family"]
        _, subj = metric.subject_means(e, names)
        last = registry.member_dir(m) / "oof_last.npz"
        inputs[f"member_{m}_last"] = last
        e_last = metric.ear_errors(report.load_oof(last, names), G)
        members[m] = {"family": fam, "mean_mm": float(e.mean()), "ci95_mm": list(metric.bootstrap(subj)),
                      "along_mm": float(metric.along_across(X, G)[0].mean()),
                      "across_mm": float(metric.along_across(X, G)[1].mean()),
                      "last_epoch_mean_mm": float(e_last.mean()),
                      "snapshot_average_gain_mm": float(e.mean() - e_last.mean())}
        families.setdefault(fam, []).append(m)
        points[f"member_{m}"] = X
    family_rows = {}
    for fam, ms in families.items():
        v = np.array([members[m]["mean_mm"] for m in ms])
        g = np.array([members[m]["snapshot_average_gain_mm"] for m in ms])
        family_rows[fam] = {"members": ms, "mean_mm": float(v.mean()), "min_mm": float(v.min()),
                            "max_mm": float(v.max()), "snapshot_average_gain_mm": float(g.mean()),
                            "snapshot_average_gain_min_mm": float(g.min()), "snapshot_average_gain_max_mm": float(g.max())}
    best_family = min(family_rows, key=lambda f: family_rows[f]["mean_mm"])
    best_member = min(members, key=lambda m: members[m]["mean_mm"])
    add("best_member", points[f"member_{best_member}"], member=best_member, family=members[best_member]["family"],
        about="the best of the members as predicted (snapshot-averaged weights, projected, no resampling)")
    print(f"  best family {best_family} {family_rows[best_family]['mean_mm']:.4f} mm, best member {best_member} "
          f"{members[best_member]['mean_mm']:.4f} mm")

    # the stage-A prior as given to the surface line, before and after the repair
    inputs["prior_repaired"], inputs["prior_raw"] = a.prior, a.prior_raw
    zr = io.load_preds(a.prior)
    rep = dict(zip(zr["names"], zr["points"]))
    replaced = {str(n): bool(r) for n, r in zip(zr["names"], zr["replaced"])}
    repair = {"ears_replaced": int(sum(replaced.values())), "replaced": sorted(n for n, r in replaced.items() if r),
              "unit": str(zr["unit"]), "k_mad": float(zr["k_mad"]),
              "tau_per_fold_mm": {str(k): float(t) for k, t in enumerate(zr["tau_folds"])},
              "tau_all_ears_mm": float(zr["tau_all"]),
              "prior_mean_mm_before": float(metric.ear_errors(report.load_oof(a.prior_raw, names), G).mean()),
              "prior_mean_mm_after": float(metric.ear_errors(np.stack([rep[n] for n in names]), G).mean())}
    P = np.stack([rep[n] for n in names])
    Q = report.load_oof(a.prior_raw, names)
    repair["replaced_ears_mm"] = {n: {"before": float(np.linalg.norm(Q[i] - G[i], axis=-1).mean()),
                                      "after": float(np.linalg.norm(P[i] - G[i], axis=-1).mean())}
                                  for i, n in enumerate(names) if replaced[n]}

    # paired comparisons
    err = {k: metric.ear_errors(X, G) for k, X in points.items()}
    to_stage_a = {k: report.paired_report(err["stage_a"], err[k], names, "stage_a", k)
                  for k in systems if k != "stage_a"}
    pairs = {"fused_vs_surface": ("surface", "fused"), "fused_vs_image": ("image", "fused"),
             "fused_vs_scalar": ("fused_scalar", "fused"), "image_vs_surface": ("surface", "image"),
             "stage_a_vs_rigid_mean": ("rigid_mean", "stage_a"), "stage_a_vs_uncorrected":
             ("stage_a_uncorrected", "stage_a"), "fused_vs_stage_a": ("stage_a", "fused"),
             "fused_vs_asm": ("asm", "fused"), "fused_vs_pointnet": ("pointnet", "fused"),
             "image_vs_single_view": ("single_view", "image"), "image_vs_first_stage": ("image_first_stage", "image"),
             "surface_vs_best_member": (f"member_{best_member}", "surface"),
             "asm_vs_pointnet": ("pointnet", "asm")}
    paired = {k: report.paired_report(err[b], err[n], names, b, n) for k, (b, n) in pairs.items()}
    for k, p in paired.items():
        print(f"  {k:<26} {p['mean_diff_mm']:+.4f} mm  95 % [{p['ci95_mm'][0]:+.4f}, {p['ci95_mm'][1]:+.4f}]  "
              f"{p['subjects_improved']}/{p['subjects']} subjects, {p['folds_improved']}/{p['folds']} folds")
    subj_err = {k: metric.subject_means(e, names)[1] for k, e in err.items()}
    corr = {k: float(np.corrcoef(subj_err[b], subj_err[n])[0, 1]) for k, (b, n) in pairs.items()}
    half = {k: p["half_width95_mm"] for k, p in paired.items()}

    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "ears": len(names),
           "subjects": len(set(e.rsplit("_", 1)[0] for e in names)), "folds": folds.n_folds(),
           "delivered": {"surface_members": len(members), "image_groups": len(json.loads(
               (RUNS_DIR / "image" / "combined" / "all" / "results.json").read_text())["groups"])},
           "systems": systems, "members": members, "families": family_rows, "best_family": best_family,
           "best_member": best_member, "paired_to_stage_a": to_stage_a, "paired": paired,
           "subject_correlation": corr,
           "min_detectable_paired_difference_mm": {"about": "half width of the 95 % subject-bootstrap interval of "
                                                   "the paired difference; it depends on the pair compared",
                                                   "registered_reference": "stage_a_vs_rigid_mean", **half},
           "repair": repair, "provenance": report.provenance_record("scripts/analysis/main_results.py", inputs)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
