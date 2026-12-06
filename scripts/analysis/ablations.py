"""Registered ablations (Table 2 of the paper): paired comparisons on the same out-of-fold predictions.

    python scripts/analysis/ablations.py [--out RUNS_DIR/analysis/ablation.json]
        [--prior CACHE/oof_prior_repaired.npz]

Every surface-line combination below runs as the delivered one (scripts/surface/eval_surface_ensemble.py):
pinna205.deep.ensemble.cross_validated_combination with p in {0, 4, 8, 12, 16} and the pooling chosen by
leave-one-fold-out inside the training folds, the repaired stage-A prior as one more source, projection onto
the surface and no resampling (the policy chosen for the delivered line in every fold). Differences are new
minus base on subjects (negative: the new system is better); `adopt` is the registered rule.
  (1) canonical-pose families against crop-frame families: the nine members of canon, canhm and canpre
      against the nine of scratch, hm and pre, with and without the prior; and the delivered 18 + prior
      against the crop-frame 9 + prior.
  (2) contour against landmark pooling, 18 members + prior, the pooling fixed and p chosen as before.
  (3) directional against scalar fusion (the assembly files), and a fixed average of the two lines
      (w = 0.5 along and across, with the post-processing of the fusion) against both.
  (4) the fused estimator against each line alone.
  (5) synthetic pretraining: every pre and canpre member against its control trained without it (as
      predicted), and the 18 + prior combination with the six controls swapped in against the delivered one.
  (6) cutout 0.2 for the image line against the base recipe (the registered adoption decision).
Reads RUNS_DIR; labels come from the ear cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import contours, folds, fusion, io, metric, report
from pinna205.config import CACHE_DIR, RUNS_DIR
from pinna205.deep import registry
from pinna205.deep.ensemble import P_GRID, POOLINGS, PRIOR_SOURCE, cross_validated_combination
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

CROP_FAMILIES = ("scratch", "hm", "pre")
CANON_FAMILIES = ("canon", "canhm", "canpre")
PRETRAINED = ("pre", "canpre")
CONTROL_SUFFIX = "_nopretrain"
FIXED_WEIGHT = 0.5


def combination(sources, families, S, names, label_of, mesh_of, poolings=POOLINGS) -> tuple[np.ndarray, dict]:
    """Out-of-fold combination of the sources (M, n, n_landmarks, 3), projected onto the surface."""
    out, fitted = cross_validated_combination(S, names, list(sources), list(families), label_of, P_GRID, poolings)
    refined = np.stack([contours.refine(out[i], mesh_of(n), None) for i, n in enumerate(names)])
    chosen = {str(k): {"p": c.p, "pooling": c.pooling,
                       "lofo_scores_mm": {f"{p:g} {q}": v for (p, q), v in c.scores.items()}}
              for k, c in fitted.items()}
    return refined, chosen


def fixed_fusion(S, I, names, label_of, mesh_of, w: float) -> tuple[np.ndarray, dict]:
    """The two lines averaged with a fixed weight w on image - surface, then the post-processing of the fusion:
    for fold k the resampling policy is chosen over the other folds (pinna205.fusion.choose_policy, with the
    fixed average in place of a fitted table) and the points are refined on the surface."""
    S, I = np.asarray(S, float), np.asarray(I, float)
    names = np.asarray(names)
    fold = np.array([folds.fold_of_ear(str(e)) for e in names])
    out = np.full(S.shape, np.nan)
    chosen = {}
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        others = sorted(set(fold[tr].tolist()))
        with folds.guard(k):
            scores = {p: [] for p in contours.POLICIES}
            for j in others:
                fit_on = np.isin(fold, others) & (fold != j)
                Gj = np.stack([label_of(str(e)) for e in names[fit_on]])
                resamplers = {p: contours.Resampler.fit(p, Gj) for p in contours.POLICIES}
                X = S[fold == j] + w * (I[fold == j] - S[fold == j])
                for e, x in zip(names[fold == j], X):
                    truth, mesh = label_of(str(e)), mesh_of(str(e))
                    for p, r in resamplers.items():
                        scores[p].append(float(np.linalg.norm(contours.refine(x, mesh, r) - truth, axis=-1).mean()))
            means = {p: float(np.mean(v)) for p, v in scores.items()}
            policy = min(means, key=means.get)
            G = np.stack([label_of(str(e)) for e in names[tr]])
            resampler = contours.Resampler.fit(policy, G)
        X = S[te] + w * (I[te] - S[te])
        out[te] = np.stack([contours.refine(x, mesh_of(str(e)), resampler) for x, e in zip(X, names[te])])
        chosen[str(k)] = {"policy": policy, "policy_scores_mm": means}
    return out, chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "ablation.json")
    ap.add_argument("--prior", type=Path, default=CACHE_DIR / "oof_prior_repaired.npz")
    a = ap.parse_args()

    es = EarSet()
    names, G = list(es.names), es.landmarks()
    by_name = {e.ear: e for e in es}
    label_of = lambda e: by_name[e].landmarks          # noqa: E731 - reported to the fold guard
    mesh_of = lambda e: by_name[e].mesh                # noqa: E731
    inputs: dict[str, Path] = {}

    # members, their controls and the prior
    preds, family = {}, {}
    for m in registry.members():
        d = registry.member_dir(m)
        family[m] = json.loads((d / "member.json").read_text())["family"]
        inputs[f"member_{m}"] = d / "oof.npz"
        preds[m] = report.load_oof(d / "oof.npz", names)
        if family[m] in PRETRAINED:
            c = m + CONTROL_SUFFIX
            inputs[f"member_{c}"] = d.parent / c / "oof.npz"
            preds[c] = report.load_oof(d.parent / c / "oof.npz", names)
            family[c] = family[m]
    inputs["prior_repaired"] = a.prior
    preds[PRIOR_SOURCE] = report.load_oof(a.prior, names)
    family[PRIOR_SOURCE] = PRIOR_SOURCE
    members = registry.members()
    crop9 = [m for m in members if family[m] in CROP_FAMILIES]
    canon9 = [m for m in members if family[m] in CANON_FAMILIES]
    controls = [m + CONTROL_SUFFIX if family[m] in PRETRAINED else m for m in members]

    def run(label: str, sources, poolings=POOLINGS, with_prior: bool = True):
        src = list(sources) + ([PRIOR_SOURCE] if with_prior else [])
        S = np.stack([preds[s] for s in src])
        X, chosen = combination(src, [family[s] for s in src], S, names, label_of, mesh_of, poolings)
        e = metric.ear_errors(X, G)
        print(f"  {label:<32} {e.mean():.4f} mm; " + ", ".join(f"fold {k}: p {c['p']:g} {c['pooling']}"
                                                              for k, c in chosen.items()), flush=True)
        return X, e, {"sources": src, "mean_mm": float(e.mean()), "chosen": chosen}

    combos: dict[str, dict] = {}
    errors: dict[str, np.ndarray] = {}
    for label, sources, poolings, with_prior in (
            ("all18_prior", members, POOLINGS, True), ("crop9_prior", crop9, POOLINGS, True),
            ("canon9_prior", canon9, POOLINGS, True), ("crop9", crop9, POOLINGS, False),
            ("canon9", canon9, POOLINGS, False), ("all18_prior_contour", members, ("contour",), True),
            ("all18_prior_landmark", members, ("landmark",), True), ("controls18_prior", controls, POOLINGS, True)):
        X, e, info = run(label, sources, poolings, with_prior)
        errors[label], combos[label] = e, info
        if label == "all18_prior":
            inputs["surface_delivered"] = RUNS_DIR / "surface" / "ensemble" / "oof_none.npz"
            delivered = report.load_oof(inputs["surface_delivered"], names)
            info["max_abs_diff_to_delivered_mm"] = float(np.abs(X - delivered).max())
            info["equals_delivered"] = bool(np.allclose(X, delivered, atol=1e-6))

    # fusion: the assembly files, a fixed average, and each line
    inputs["surface"] = RUNS_DIR / "surface" / "ensemble" / "oof_none.npz"
    inputs["image"] = RUNS_DIR / "image" / "combined" / "adopted" / "oof.npz"
    inputs["fused"] = RUNS_DIR / "assembly" / "oof.npz"
    inputs["fused_scalar"] = RUNS_DIR / "assembly" / "oof_scalar.npz"
    S = report.load_oof(inputs["surface"], names)
    I = report.load_oof(inputs["image"], names)
    errors["surface"], errors["image"] = metric.ear_errors(S, G), metric.ear_errors(I, G)
    errors["fused"] = metric.ear_errors(report.load_oof(inputs["fused"], names), G)
    errors["fused_scalar"] = metric.ear_errors(report.load_oof(inputs["fused_scalar"], names), G)
    Xh, chosen_h = fixed_fusion(S, I, names, label_of, mesh_of, FIXED_WEIGHT)
    errors["fixed_half"] = metric.ear_errors(Xh, G)
    raw_half = metric.ear_errors(S + FIXED_WEIGHT * (I - S), G)
    combos["fixed_half"] = {"weight": FIXED_WEIGHT, "mean_mm": float(errors["fixed_half"].mean()),
                            "unrefined_mean_mm": float(raw_half.mean()), "chosen": chosen_h}
    print(f"  fixed 0.5 average: {errors['fixed_half'].mean():.4f} mm (unrefined {raw_half.mean():.4f})", flush=True)
    # the fusion tables fitted and scored on the same ears: the optimism of a per-landmark table
    in_sample = {}
    for mode, scalar in (("directional", False), ("scalar", True)):
        table = fusion.fit(S, I, G, scalar=scalar)
        Xs = table.apply(S, I)
        Xs = np.stack([contours.refine(x, mesh_of(e), None) for x, e in zip(Xs, names)])
        in_sample[mode] = {"mean_mm": float(metric.ear_errors(Xs, G).mean()),
                           "unrefined_mean_mm": float(metric.ear_errors(table.apply(S, I), G).mean())}
    combos["fusion_in_sample"] = {"about": "tables fitted on all 110 ears and scored on them (not out of fold)",
                                  **in_sample, "out_of_fold_mean_mm": {"directional": float(errors["fused"].mean()),
                                                                       "scalar": float(errors["fused_scalar"].mean())}}
    print(f"  fusion tables in sample: directional {in_sample['directional']['mean_mm']:.4f} mm, scalar "
          f"{in_sample['scalar']['mean_mm']:.4f} mm", flush=True)
    asm_doc = json.loads((RUNS_DIR / "assembly" / "assembly.json").read_text())
    tables = {mode: {k: {"mean_along": float(np.mean(v["wt"])), "mean_across": float(np.mean(v["wb"])),
                         "share_along_equal_across": float(np.mean(np.isclose(v["wt"], v["wb"])))}
                     for k, v in asm_doc["folds"][mode].items()} for mode in asm_doc["folds"]}

    # members with and without synthetic pretraining, as predicted
    for m in members:
        if family[m] in PRETRAINED:
            errors[m], errors[m + CONTROL_SUFFIX] = (metric.ear_errors(preds[m], G),
                                                    metric.ear_errors(preds[m + CONTROL_SUFFIX], G))

    # cutout 0.2 against the base recipe of the image line
    inputs["image_base"] = RUNS_DIR / "image" / "combined" / "all" / "oof.npz"
    inputs["image_cutout02"] = RUNS_DIR / "variants" / "cutout02" / "image" / "combined" / "all" / "oof.npz"
    errors["image_base"] = metric.ear_errors(report.load_oof(inputs["image_base"], names), G)
    errors["image_cutout02"] = metric.ear_errors(report.load_oof(inputs["image_cutout02"], names), G)
    adopted = json.loads((RUNS_DIR / "image" / "adopted.json").read_text())

    pairs = {"canon_vs_crop_with_prior": ("crop9_prior", "canon9_prior"),
             "canon_vs_crop_without_prior": ("crop9", "canon9"),
             "all18_vs_crop9_with_prior": ("crop9_prior", "all18_prior"),
             "contour_vs_landmark_pooling": ("all18_prior_landmark", "all18_prior_contour"),
             "directional_vs_scalar": ("fused_scalar", "fused"),
             "fixed_half_vs_directional": ("fused", "fixed_half"),
             "fixed_half_vs_scalar": ("fused_scalar", "fixed_half"),
             "fused_vs_surface": ("surface", "fused"), "fused_vs_image": ("image", "fused"),
             "pretrain_combination": ("controls18_prior", "all18_prior"),
             "cutout02_vs_base": ("image_base", "image_cutout02")}
    for m in members:
        if family[m] in PRETRAINED:
            pairs[f"pretrain_{m}"] = (m + CONTROL_SUFFIX, m)
    comparisons = {k: report.paired_report(errors[b], errors[n], names, b, n) for k, (b, n) in pairs.items()}
    for k, p in comparisons.items():
        print(f"  {k:<30} base {p['base_mean_mm']:.4f} new {p['new_mean_mm']:.4f}  {p['mean_diff_mm']:+.4f} mm  "
              f"95 % [{p['ci95_mm'][0]:+.4f}, {p['ci95_mm'][1]:+.4f}]  {p['subjects_improved']}/{p['subjects']}  "
              f"{p['folds_improved']}/{p['folds']} folds  adopt {p['adopt']}")

    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "ears": len(names),
           "settings": {"p_grid": list(P_GRID), "poolings": list(POOLINGS), "resample": "none",
                        "projection": "contours.refine, two rounds", "fixed_weight": FIXED_WEIGHT},
           "families": {"crop_frame": list(CROP_FAMILIES), "canonical": list(CANON_FAMILIES)},
           "combinations": combos, "fusion_tables": tables, "comparisons": comparisons,
           "cutout_decision": {"adopted": adopted["adopted"], "rule": adopted["rule"]},
           "provenance": report.provenance_record("scripts/analysis/ablations.py", inputs)}
    report.write_json(a.out, doc)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
