"""Ensemble-size curves of one line: the out-of-fold error as sources are added in random orders, the knee that
sets the delivered size, and the single-model rows. The definitions are stated in pinna205/ensemble_size.py.

    python scripts/analysis/ensemble_size.py --line surface|image [--orders 20] [--seed 0] [--kinds K ...]
        [--members M ... | --groups G ...] [--prior PATH] [--resample none] [--fast] [--workers N] [--fresh]

Surface line: the members' out-of-fold predictions RUNS_DIR/surface/<member>/oof.npz (default: every member of
configs/surface_members.json that has them). A subset is combined as scripts/surface/eval_surface_ensemble.py
combines all members: pinna205.deep.ensemble.cross_validated_combination, whose weights, p and pooling for fold
k are estimated inside folds.guard(k) on the other folds, then refinement on the surface with the resampling
policy fitted on the training folds. --prior adds the stage-A prior to every subset as a source that is not
counted in the size; give the prior given to eval_surface_ensemble.py, so that the curve ends at the delivered
combination.
Image line: the groups' RUNS_DIR/image/<group>/oof_f<k>.npz (default: every group of configs/image_groups.json
that has them), combined by pinna205.image.combine.cross_validate with the grid, shape-fit weight and pooling of
that file: K, lam and wpow are chosen for fold k by a selection nested inside its training folds.
--fast (image line) is an approximation that makes a subset cost one fit per fold instead of a nested selection:
K, lam and wpow are fixed, per fold, at the values that the selection chose for the full ensemble. The settings
of fold k still never see fold k, and the full ensemble is the same as without --fast; a smaller subset is
scored with settings chosen for another subset. The surface line has no such option: there the settings depend
strongly on the subset (with p fixed at the value chosen for all members, a few members and the prior can end up
on the prior), and its exact run costs far less.

Kinds of order (default: surface rounds then blocks, image random): the knee of the first kind is reported as
the delivered size. Every distinct subset is combined once, in --workers forked processes that share the meshes
of the ears; its per-ear errors are kept in a cache under RUNS_DIR/analysis/cache/, specific to the inputs, the
settings and the code, so that an interrupted run resumes (--fresh starts again). Writes
RUNS_DIR/analysis/ensemble_size_<line>.json (orders, curve of every order, mean curve, intervals and half
widths, gains, knees, single-model rows, hashes of the input files) and ensemble_size_<line>.png. P205_RUNS
moves inputs and outputs, e.g. to a smoke directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from pinna205 import contours, ensemble_size, folds, io, metric, provenance, report
from pinna205.config import HOME, RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA

OUT_DIR = RUNS_DIR / "analysis"
DEFAULT_KINDS = {"surface": ("rounds", "blocks"), "image": ("random",)}
UNIT = {"surface": "members", "image": "view groups"}
COLOURS = ("#2a78d6", "#eb6834", "#1baf7a")          # categorical slots 1-3, checked for colour-blind readers
MARKERS = ("o", "s", "^")


def rel(path: Path) -> str:
    """A path as recorded in the result file: relative to RUNS_DIR or to the P205 home, never the absolute path
    of a machine (the inputs may be reached through links)."""
    path = Path(path)
    for p, base in ((path, RUNS_DIR), (path.resolve(), RUNS_DIR.resolve()), (path, HOME), (path.resolve(), HOME.resolve())):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return path.name


def hashes(paths) -> dict[str, str]:
    return {rel(p): provenance.file_hash(p) for p in paths}


def load_member(name: str) -> tuple[str, dict, dict]:
    """(family, {ear: points}, {file: sha256}) of a member, read as eval_surface_ensemble.py reads it."""
    from pinna205.deep import registry
    d = registry.member_dir(name)
    path = d / "oof.npz"
    if not path.exists():
        raise SystemExit(f"{name}: no out-of-fold predictions {path}; run scripts/surface/merge_snapshots.py")
    z = io.load_preds(path)
    if np.any(z["fold"] < 0):
        raise SystemExit(f"{name}: predictions of a model trained on all ears are not out-of-fold")
    family = json.loads((d / "member.json").read_text())["family"]
    return family, dict(zip(z["names"], z["points"])), hashes([d / "member.json", path])


def load_group(name: str) -> tuple[str, dict, dict]:
    """(family, {ear: points}, {file: sha256}) of a view group, merged over its per-fold files; every group is a
    family of its own."""
    from pinna205.image.train import RUNS
    files = sorted((RUNS / name).glob("oof_f*.npz"))
    if not files:
        raise SystemExit(f"no out-of-fold predictions of {name} in {RUNS / name}")
    out = {}
    for f in files:
        d = io.load_preds(f)
        out.update(zip(d["names"], d["points"]))
    return name, out, hashes(files)


def present(line: str) -> list[str]:
    """Registered sources of a line that have out-of-fold predictions."""
    if line == "surface":
        from pinna205.deep import registry
        return [m for m in registry.members() if (registry.member_dir(m) / "oof.npz").exists()]
    from pinna205.image.train import RUNS, load_groups
    return [g for g in load_groups()["groups"] if any((RUNS / g).glob("oof_f*.npz"))]


def readers(es: EarSet):
    """Label and mesh of an ear by name; the label is reported to the fold guard."""
    by_name = {e.ear: e for e in es}
    return (lambda ear: by_name[ear].landmarks), (lambda ear: by_name[ear].mesh)


def build_search_trees(es: EarSet) -> None:
    """Load every mesh and build its search tree in this process, so that forked workers share them (about 2 GB
    for the 110 ears) instead of each building its own."""
    for e in es:
        e.mesh.nearest.on_surface(e.mesh.vertices[:1])


def code_digest() -> str:
    """Hash of the code that turns a subset into errors, part of the key of the cache."""
    from pinna205 import shape
    from pinna205.deep import ensemble
    from pinna205.image import combine, ssm2d
    h = hashlib.sha256()
    for m in (contours, ensemble_size, metric, shape, ensemble, combine, ssm2d):
        h.update(Path(m.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def surface_combination(S, sources, families, n_members, ears, label_of, mesh_of, policy):
    """combine(subset) of the surface line: the members at `subset` plus every source after the first
    `n_members` (the prior), combined fold-honestly and refined on the surface."""
    from pinna205.deep.data import fit_resampler
    from pinna205.deep.ensemble import P_GRID, POOLINGS, cross_validated_combination
    fold = np.array([folds.fold_of_ear(e) for e in ears])
    resamplers = {}
    for k in sorted(set(fold.tolist())):
        with folds.guard(k):
            resamplers[k] = fit_resampler(policy, [e for e, f in zip(ears, fold) if f != k])

    def combine(subset):
        idx = list(subset) + list(range(n_members, len(sources)))
        combined, _ = cross_validated_combination(S[idx], ears, [sources[i] for i in idx],
                                                  [families[i] for i in idx], label_of, P_GRID, POOLINGS)
        return np.stack([contours.refine(combined[i], mesh_of(e), resamplers[fold[i]]) for i, e in enumerate(ears)])
    return combine


def image_cross_validate_fixed(groups, preds, ears, label_of, mesh_of, policy, settings, ssm_weight, pool):
    """pinna205.image.combine.cross_validate with the settings of every fold given instead of selected."""
    from pinna205.contours import Resampler
    from pinna205.image import combine
    fold = np.array([folds.fold_of_ear(e) for e in ears])
    out = np.full((len(ears),) + np.shape(preds)[2:], np.nan)
    for k in sorted(set(fold.tolist())):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        with folds.guard(k):
            labels = np.stack([label_of(ears[i]) for i in tr])
            comb = combine.Combiner.fit(groups, preds[:, tr], labels, resampler=Resampler.fit(policy, labels),
                                        ssm_weight=ssm_weight, pool=pool, **settings[k])
            for i in te:
                out[i] = comb(preds[:, i], mesh_of(ears[i]))
    return out


def image_combination(P, groups, ears, label_of, mesh_of, policy, cfg, fixed=None):
    """combine(subset) of the image line: nested selection of K, lam and wpow per fold, or `fixed`
    {fold: settings} (--fast)."""
    from pinna205.image import combine
    grid = {k: tuple(v) for k, v in cfg["grid"].items()}

    def combine_subset(subset):
        idx = list(subset)
        names = [groups[i] for i in idx]
        if fixed is None:
            out, _ = combine.cross_validate(names, P[idx], ears, label_of, mesh_of, policy, grid,
                                            cfg["ssm_weight"], cfg["pool"], log=lambda m: None)
            return out
        return image_cross_validate_fixed(names, P[idx], ears, label_of, mesh_of, policy, fixed,
                                          cfg["ssm_weight"], cfg["pool"])
    return combine_subset


def image_full_settings(P, groups, ears, label_of, mesh_of, policy, cfg) -> dict:
    """K, lam and wpow chosen per fold for all groups by the nested selection (--fast)."""
    from pinna205.image import combine
    _, report = combine.cross_validate(groups, P, ears, label_of, mesh_of, policy,
                                       {k: tuple(v) for k, v in cfg["grid"].items()}, cfg["ssm_weight"],
                                       cfg["pool"], log=lambda m: None)
    return {k: r["chosen"] for k, r in report.items()}


def full_settings(cache_dir: Path, run) -> dict:
    """Settings chosen per fold for the full ensemble (--fast), kept in the cache directory."""
    path = cache_dir / "full_ensemble_settings.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    t0 = time.time()
    settings = run()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in settings.items()}, indent=1))
    print(f"settings of the full ensemble chosen in {time.time() - t0:.0f} s: {settings}", flush=True)
    return settings


def figure(doc: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    n = 0
    for j, (kind, s) in enumerate(doc["kinds"].items()):
        x, m, h = np.array(s["sizes"]), np.array(s["mean_mm"]), np.array(s["half_width_mm"])
        c, mk, k = COLOURS[j % len(COLOURS)], MARKERS[j % len(MARKERS)], s["knee"]
        n = max(n, len(x))
        ax.fill_between(x, s["min_mm"], s["max_mm"], color=c, alpha=0.14, linewidth=0)
        ax.errorbar(x, m, yerr=h, color=c, linewidth=1.5, marker=mk, markersize=4.5, capsize=2,
                    elinewidth=0.8, label=f"{kind}: mean of {len(s['orders'])} orders, knee {k}")
        ax.plot([k], [m[k - 1]], marker=mk, markersize=12, markerfacecolor="none", markeredgecolor=c,
                markeredgewidth=1.6, zorder=5)
        ax.annotate(f"{kind}: knee {k}", (k, m[k - 1]), xytext=(7, 9 + 11 * j), textcoords="offset points",
                    fontsize=8, color="#52514e")
    ax.set_xticks(range(1, n + 1))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_xlabel(f"number of {UNIT[doc['line']]}")
    ax.set_ylabel("out-of-fold error (mm)")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"{doc['line'].capitalize()} line: error against ensemble size", fontsize=10, loc="left")
    fig.text(0.01, 0.01, "Bars: 95 % subject-bootstrap interval of the mean over orders. Bands: range of the "
             "orders. Open marker: knee.", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--line", required=True, choices=sorted(DEFAULT_KINDS))
    ap.add_argument("--orders", type=int, default=20, help="random orders per kind")
    ap.add_argument("--seed", type=int, default=0, help="seed of the orders")
    ap.add_argument("--kinds", nargs="+", choices=ensemble_size.ORDER_KINDS, default=None)
    ap.add_argument("--members", "--groups", dest="sources", nargs="+", default=None,
                    help="members (surface) or view groups (image); default: all that have predictions")
    ap.add_argument("--prior", type=Path, default=None, help="surface: stage-A prior added to every subset")
    ap.add_argument("--resample", choices=contours.POLICIES, default="none")
    ap.add_argument("--fast", action="store_true", help="image: fix K, lam, wpow at those of the full ensemble")
    ap.add_argument("--workers", type=int, default=1, help="processes that combine subsets in parallel")
    ap.add_argument("--fresh", action="store_true", help="ignore the cache of earlier runs")
    a = ap.parse_args()
    if a.prior and a.line != "surface":
        ap.error("--prior is a source of the surface line")
    if a.fast and a.line != "image":
        ap.error("--fast is an approximation of the image line")
    kinds = list(a.kinds or DEFAULT_KINDS[a.line])
    t_start = time.time()

    names = a.sources or present(a.line)
    if not names:
        raise SystemExit(f"no {UNIT[a.line]} with out-of-fold predictions under {RUNS_DIR}")
    loaded = [(load_member if a.line == "surface" else load_group)(n) for n in names]
    families = [f for f, _, _ in loaded]
    preds = [p for _, p, _ in loaded]
    sources = [{"name": n, "family": f, "files": h} for n, (f, _, h) in zip(names, loaded)]
    fixed_sources = []
    if a.prior:
        from pinna205.deep.ensemble import PRIOR_SOURCE
        z = io.load_preds(a.prior)
        preds.append(dict(zip(z["names"], z["points"])))
        fixed_sources.append({"name": PRIOR_SOURCE, "family": PRIOR_SOURCE, "files": hashes([a.prior])})
    ears = [e for e in folds.ears() if all(e in p for p in preds)]
    if len(ears) < len(folds.ears()):
        print(f"note: {len(ears)} of {len(folds.ears())} ears are covered by every source")
    S = np.stack([np.stack([p[e] for e in ears]) for p in preds])         # (sources, ears, landmarks, 3)
    es = EarSet(ears=ears)
    label_of, mesh_of = readers(es)

    if a.line == "surface":
        from pinna205.deep.ensemble import P_GRID, POOLINGS
        settings = {"p_grid": list(P_GRID), "poolings": list(POOLINGS)}
    else:
        from pinna205.image.train import load_groups
        cfg = load_groups()["combine"]
        settings = {"grid": cfg["grid"], "ssm_weight": cfg["ssm_weight"], "pool": cfg["pool"]}
    context = {"line": a.line, "schema": SCHEMA.name, "ears": ears, "resample": a.resample, "fast": a.fast,
               "sources": sources, "fixed_sources": fixed_sources, "settings": settings, "code": code_digest()}
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = OUT_DIR / "cache" / f"ensemble_size_{a.line}_{digest}"
    if a.fresh and cache_dir.exists():
        shutil.rmtree(cache_dir)
    print(f"{a.line} line: {len(names)} {UNIT[a.line]}" + (" and the prior" if fixed_sources else "")
          + f", {len(ears)} ears, resampling {a.resample}{', fast' if a.fast else ''}; cache {cache_dir}",
          flush=True)

    per_fold = None
    if a.line == "surface":
        every = names + [s["name"] for s in fixed_sources]
        every_family = families + [s["family"] for s in fixed_sources]
        combine = surface_combination(S, every, every_family, len(names), ears, label_of, mesh_of, a.resample)
    else:
        if a.fast:
            per_fold = full_settings(cache_dir, lambda: image_full_settings(S, names, ears, label_of, mesh_of,
                                                                             a.resample, cfg))
        combine = image_combination(S, names, ears, label_of, mesh_of, a.resample, cfg, per_fold)

    if a.workers > 1:
        build_search_trees(es)
    labels = es.landmarks()          # for scoring only: the combinations read labels under folds.guard
    scorer = ensemble_size.SubsetScorer(combine, labels, ears, names, cache_dir, log=lambda m: print(m, flush=True))
    result = ensemble_size.analyse(names, families, scorer, kinds, a.orders, a.seed, preds=S[:len(names)],
                                   workers=a.workers, log=lambda m: print(m, flush=True))
    doc = {"schema": SCHEMA.name, "line": a.line,
           "about": "ensemble-size curves; orders, curves, intervals and knee as defined in pinna205/ensemble_size.py",
           "script": "scripts/analysis/ensemble_size.py", "command": report.command_line(),
           "settings": {"orders": a.orders, "seed": a.seed, "kinds": kinds, "resample": a.resample, "fast": a.fast,
                        "workers": a.workers, "level": ensemble_size.LEVEL, "n_boot": metric.N_BOOT,
                        "boot_seed": metric.SEED, **settings},
           "sources": sources, "fixed_sources": fixed_sources, "ears": len(ears),
           "subjects": len({e.rsplit("_", 1)[0] for e in ears}),
           "delivered": {"kind": kinds[0], "size": result["kinds"][kinds[0]]["knee"]}, **result,
           "full_ensemble_settings_per_fold": {str(k): v for k, v in per_fold.items()} if per_fold else None,
           "cache": rel(cache_dir), "minutes": round((time.time() - t_start) / 60, 2),
           "code": provenance.code_version(), "time": provenance.now()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"ensemble_size_{a.line}.json"
    out.write_text(json.dumps(doc, indent=1))
    figure(doc, out.with_suffix(".png"))
    for kind in kinds:
        s = doc["kinds"][kind]
        print(f"{kind}: knee {s['knee']} (registered rule); post-hoc knees at a gain below "
              + ", ".join(f"{t} mm: {k}" for t, k in s["knee_posthoc_gain_mm"].items())
              + f"; full ensemble {s['mean_mm'][-1]:.4f} mm (interval {s['ci_mm'][-1][0]:.4f}-{s['ci_mm'][-1][1]:.4f})")
    for fam, r in doc["single_model"]["combined"].items():
        print(f"  {fam:<24} single model {r['mean_mm']:.4f} mm, range {r['min_mm']:.4f}-{r['max_mm']:.4f} "
              f"over {r['n']}")
    t = result["timing"]
    print(f"delivered size {doc['delivered']['size']} ({kinds[0]}); {t['combined']} subsets combined in "
          f"{t['seconds']:.0f} s of process time, {t['read_back']} read back; written {out} and "
          f"{out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
