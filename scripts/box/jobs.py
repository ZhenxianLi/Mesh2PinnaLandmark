"""Job lists of the runs on the rented machine, one list per phase, for scripts/box/queue.py.

    python scripts/box/jobs.py PHASE [--workers N] [--shard 100] [--count 2000] > jobs_PHASE.txt

Phases, in the order of scripts/box/run_all.sh (a phase only starts when the one before has finished):
  cache       CPU, one slot: the ear cache alone (the first job of prep), for a machine that runs only the
              CPU phases (asm, learning_corr, learning_stage_a)
  prep        CPU, one slot: ear cache, registrations of the six template sets (folds 0-4 and all ears),
              stage-A cross-validation and out-of-fold prior, all-ears stage-A model, rigid ladder, surface
              operators, crop-pose views
  synthetic   CPU: synthetic pools of the five folds and of all ears, in shards
  image1      GPU: the crop-pose groups, the folds and then the all-ears model of each group
  surface1    GPU: the members that do not read the prior (scratch, hm), one job per member and fold
  image2a     CPU, one slot: first-stage combination, canonical poses, canonical-pose views
  image2      GPU: the canonical-pose groups
  image3      CPU, one slot: combination of all groups under the three resampling policies
  image1_alt, image2a_alt, image2_alt, image3_alt
              the same for the registered alternative of the image line (VARIANTS), under RUNS_DIR/variants/
  image_adopt CPU, one slot: the registered adoption rule decides between the image line and its alternative;
              the adopted combination is copied to RUNS_DIR/image/combined/adopted/
  image_bundle  CPU, one slot: bundle of the adopted image line
  pretrain    GPU: synthetic pretraining of the five folds and of the all-ears model
  repair      CPU, one slot: repair of the stage-A prior with the adopted image line
  surface2    GPU: the members that read the prior (pre, canon, canhm, canpre), on the repaired prior
  surface3    one slot: snapshot merge, combination of the members under the three policies, surface bundle
  fusion      CPU, one slot: fusion of the two lines, delivered assembly, package check, fold-honesty check
  pointnet, asm  the PointNet (GPU) and ASM (CPU) baselines, one job per fold
  pointnet_collect, asm_collect  CPU, one slot: collection of the baseline folds
  ablation    GPU: the families with synthetic pretraining trained again without it (the control arm)
  ablation_merge  one slot: snapshot merge of the control arm
  learning    GPU: learning curves, a share of the training subjects of every fold (LC_FRACS) x LC_SEEDS, for
              the representative member of each line (LC_SURFACE, LC_IMAGE; the adopted image recipe), and the
              image group with all training subjects for the seeds the main runs lack
  learning_merge  one slot: snapshot merge of the surface members of the learning curves
  learning_corr   CPU, one slot: stage-A registrations of the training subsets
  learning_stage_a  CPU, one slot: stage-A cross-validation on the training subsets
A job is skipped when its marker exists: the result file the script writes last, or RUNS_DIR/box/<name>.done,
written only after the command succeeded.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from pinna205 import folds
from pinna205.config import CACHE_DIR, MODEL_DIR, REPO_ROOT, RUNS_DIR

PY = sys.executable
MARKS = RUNS_DIR / "box"
POLICIES = ("none", "uniform", "learned")
PRIOR_FREE = ("scratch", "hm")
VARIANTS = {"cutout02": ["cutout=0.2"]}        # registered alternatives of the image line: training settings
ALT = "cutout02"
ADOPTED = RUNS_DIR / "image" / "adopted.json"
LC_FRACS = (0.25, 0.5, 0.75)
LC_SEEDS = (0, 1, 2)
LC_SURFACE = "scratch"                         # family of the surface line in the learning curves
LC_IMAGE = "resunet_crop_t0_p20"               # group of the image line in the learning curves


def script(path: str, *args) -> list[str]:
    return [PY, str(REPO_ROOT / "scripts" / path), *map(str, args)]


def job(name: str, command: list[str], marker=None) -> str:
    """One line of a job file; without a marker of its own the command touches RUNS_DIR/box/<name>.done."""
    if marker is None:
        marker = MARKS / f"{name}.done"
        command = ["bash", "-c", f"{shlex.join(command)} && mkdir -p {shlex.quote(str(MARKS))} "
                                 f"&& touch {shlex.quote(str(marker))}"]
    return f"{name} {marker} {shlex.join(command)}"


def config(name: str) -> dict:
    return json.loads((REPO_ROOT / "configs" / name).read_text())


def all_folds() -> list[int]:
    return list(range(folds.n_folds()))


def variant_runs(v: str | None) -> Path:
    """Runs directory of the image line (v None) or of a registered alternative of it."""
    return RUNS_DIR if v is None else RUNS_DIR / "variants" / v


def in_variant(v: str | None, command: list[str]) -> list[str]:
    return command if v is None else ["env", f"P205_RUNS={variant_runs(v)}", *command]


def views_dir(v: str | None) -> Path:
    """View caches of an alternative: its own canonical-pose renders, the crop-pose renders shared."""
    return CACHE_DIR / "views" if v is None else CACHE_DIR / f"views_{v}"


def link_views(v: str | None) -> str:
    """Shell step that gives an alternative the shared crop-pose renders; idempotent, so every job may run it."""
    if v is None:
        return "true"
    crop, link = shlex.quote(str(CACHE_DIR / "views" / "crop")), shlex.quote(str(views_dir(v) / "crop"))
    return f"mkdir -p {shlex.quote(str(views_dir(v)))} && ln -sfn {crop} {link}"


def suffix(v: str | None) -> str:
    return "" if v is None else f"_{v}"


def adopted() -> str | None:
    """The image recipe chosen by image_adopt: None for the base recipe, else the name of the alternative."""
    if not ADOPTED.exists():
        raise SystemExit(f"{ADOPTED} missing; run the phase image_adopt first")
    v = json.loads(ADOPTED.read_text())["adopted"]
    return None if v == "base" else v


def pct(f: float) -> int:
    return round(100 * f)


def cache(a) -> list[str]:
    return [job("cache", script("stage_a/build_cache.py", "--workers", a.workers))]


def prep(a) -> list[str]:
    w = a.workers
    out = cache(a)
    out += [job(f"registration_{k if k >= 0 else 'all'}",
                script("stage_a/build_correspondence.py", "--fold", k, "--workers", w)) for k in [*all_folds(), -1]]
    out += [job("stage_a_cv", script("stage_a/cross_validate.py", "--write-oof", "--workers", w)),
            job("stage_a_final", script("stage_a/train_final.py", "--workers", w)),
            job("ladder", script("baselines/ladder.py")),
            job("operators", script("surface/build_operators.py", "--k", 128, "--workers", w)),
            job("views_crop", script("image/build_views.py", "--workers", w))]
    return out


def synthetic(a) -> list[str]:
    out = []
    for k in [*all_folds(), -1]:
        for start in range(0, a.count, a.shard):
            tag = f"synthetic_{k if k >= 0 else 'all'}_{start:05d}"
            out.append(job(tag, script("surface/build_synthetic.py", "--fold", k, "--start", start, "--count",
                                       min(a.shard, a.count - start), "--workers", 1)))
    return out


def image_groups(pose: str, v: str | None = None) -> list[str]:
    out = []
    extra = [] if v is None else ["--set", *VARIANTS[v], "--views-dir", views_dir(v)]
    for name, g in config("image_groups.json")["groups"].items():
        if g["pose"] == pose:
            folds_cmd = in_variant(v, script("image/train_group.py", name, *extra))
            final_cmd = in_variant(v, script("image/train_group.py", name, "--final", *extra))
            out.append(job(f"image_{name}{suffix(v)}", ["bash", "-c", f"{link_views(v)} && {shlex.join(folds_cmd)} "
                                                                     f"&& {shlex.join(final_cmd)}"],
                           variant_runs(v) / "image" / name / "final.pt"))
    return out


def members(prior_free: bool) -> list[str]:
    reg = config("surface_members.json")["members"]
    out = []
    for m, spec in reg.items():
        if (spec["family"] in PRIOR_FREE) != prior_free:
            continue
        prior = [] if prior_free else ["--prior", CACHE_DIR / "oof_prior_repaired.npz"]
        d = RUNS_DIR / "surface" / m
        out += [job(f"surface_{m}_f{k}", script("surface/train_member.py", "--member", m, "--fold", k, *prior),
                    d / f"fold{k}_results.json") for k in all_folds()]
        out.append(job(f"surface_{m}_final", script("surface/train_member.py", "--member", m, "--final", *prior),
                       d / "final_results.json"))
    return out


def image2a(a, v: str | None = None) -> list[str]:
    views = [] if v is None else ["--views-dir", views_dir(v)]
    return [
        job(f"image_first_stage{suffix(v)}",
            in_variant(v, script("image/combine.py", "first", "--first-stage", "--resample", "none"))),
        job(f"image_canonical_pose{suffix(v)}", in_variant(v, script("image/canonical_pose.py"))),
        job(f"views_canonical{suffix(v)}",
            in_variant(v, script("image/build_views.py", "--canonical", "--workers", a.workers, *views)))]


def image3(a, v: str | None = None) -> list[str]:
    return [job(f"image_combine_{p}{suffix(v)}",
                in_variant(v, script("image/combine.py", "all" if p == "none" else f"all_{p}", "--resample", p)))
            for p in POLICIES]


def image_adopt(a) -> list[str]:
    return [job("image_adopt", script("image/adopt_variant.py", "--alt", ALT, "--alt-runs", variant_runs(ALT)),
                ADOPTED)]


def image_bundle(a) -> list[str]:
    v = adopted()
    return [job("image_bundle", in_variant(v, script("image/build_bundle.py", "--out", MODEL_DIR / "image")))]


def pretrain(a) -> list[str]:
    out = [job(f"pretrain_f{k}", script("surface/pretrain_synthetic.py", "--fold", k),
               RUNS_DIR / "surface" / "pretrain" / f"fold{k}.pt") for k in all_folds()]
    return out + [job("pretrain_final", script("surface/pretrain_synthetic.py", "--final"),
                      RUNS_DIR / "surface" / "pretrain" / "final.pt")]


def adopted_image_oof() -> Path:
    return RUNS_DIR / "image" / "combined" / "adopted" / "oof.npz"


def repair(a) -> list[str]:
    return [job("repair_prior", script("surface/repair_prior.py", "--image", adopted_image_oof()))]


def surface3(a) -> list[str]:
    names = list(config("surface_members.json")["members"])
    prior = CACHE_DIR / "oof_prior_repaired.npz"
    ens = RUNS_DIR / "surface" / "ensemble"
    out = [job("surface_merge", script("surface/merge_snapshots.py", *names))]
    for p in POLICIES:
        extra = ["--table", ens / "table.npz"] if p == "none" else []
        out.append(job(f"surface_combine_{p}", script("surface/eval_surface_ensemble.py", *names, "--prior", prior,
                                                      "--resample", p, "--out", ens / f"oof_{p}.npz", *extra)))
    return out + [job("surface_bundle", script("surface/bundle_surface.py", "--table", ens / "table.npz"))]


def fusion(a) -> list[str]:
    surface = RUNS_DIR / "surface" / "ensemble" / "oof_none.npz"
    image = adopted_image_oof()
    return [job("fusion_eval", script("assembly/eval_assembly.py", "--surface", surface, "--image", image)),
            job("fusion_build", script("assembly/build_assembly.py", "--surface", surface, "--image", image,
                                       "--repaired-prior", CACHE_DIR / "oof_prior_repaired.npz")),
            job("verify_package", script("verify_package.py")),
            job("fold_honesty", script("check_fold_honesty.py"))]


def pointnet(a) -> list[str]:
    return [job(f"pointnet_f{k}", script("baselines/pointnet_regressor.py", "--fold", k)) for k in all_folds()]


def asm(a) -> list[str]:
    return [job(f"asm_f{k}", script("baselines/asm.py", "--fold", k)) for k in all_folds()]


def pointnet_collect(a) -> list[str]:
    return [job("pointnet_collect", script("baselines/pointnet_regressor.py", "--collect"))]


def asm_collect(a) -> list[str]:
    return [job("asm_collect", script("baselines/asm.py", "--collect"))]


def pretrained_members() -> list[str]:
    reg = config("surface_members.json")
    return [m for m, spec in reg["members"].items() if reg["families"][spec["family"]].get("pretrain")]


def ablation(a) -> list[str]:
    prior = ["--prior", CACHE_DIR / "oof_prior_repaired.npz"]
    return [job(f"surface_{m}_nopretrain_f{k}",
                script("surface/train_member.py", "--member", m, "--fold", k, "--skip-pretrain", *prior),
                RUNS_DIR / "surface" / f"{m}_nopretrain" / f"fold{k}_results.json")
            for m in pretrained_members() for k in all_folds()]


def ablation_merge(a) -> list[str]:
    return [job("surface_merge_nopretrain",
                script("surface/merge_snapshots.py", *[f"{m}_nopretrain" for m in pretrained_members()]))]


def lc_surface_names() -> list[tuple[str, str, float, int]]:
    """(run name, member, share, seed) of the surface runs of the learning curves."""
    return [(f"{LC_SURFACE}_s{s}_lc{pct(f)}", f"{LC_SURFACE}_s{s}", f, s) for s in LC_SEEDS for f in LC_FRACS]


def learning(a) -> list[str]:
    out = []
    for name, member, f, s in lc_surface_names():
        out += [job(f"surface_{name}_f{k}",
                    script("surface/train_member.py", "--member", member, "--fold", k, "--train-frac", f,
                           "--train-seed", s, "--name", name),
                    RUNS_DIR / "surface" / name / f"fold{k}_results.json") for k in all_folds()]
    if not ADOPTED.exists():
        # the image runs follow the recipe that image_adopt chooses; until then only the surface runs are listed
        return out + ["# image learning curves: waiting for image_adopt"]
    v = adopted()
    settings = [] if v is None else VARIANTS[v]
    for s in LC_SEEDS:
        # the image group of the main runs has seed 0 only; the other seeds also get the whole training set
        for f in [*LC_FRACS, *([1.0] if s else [])]:
            tag = f"lc{pct(f)}_s{s}"
            out.append(job(f"image_{LC_IMAGE}_{tag}",
                           script("image/train_group.py", LC_IMAGE, "--train-frac", f, "--train-seed", s, "--tag",
                                  tag, "--set", f"seed={s}", *settings),
                           RUNS_DIR / "image" / f"{LC_IMAGE}_{tag}" / f"oof_f{all_folds()[-1]}.npz"))
    return out


def learning_merge(a) -> list[str]:
    return [job("surface_merge_lc", script("surface/merge_snapshots.py", *[n for n, *_ in lc_surface_names()]))]


def learning_corr(a) -> list[str]:
    return [job(f"registration_f{k}_lc{pct(f)}_s{s}",
                script("stage_a/build_correspondence.py", "--fold", k, "--train-frac", f, "--train-seed", s,
                       "--workers", a.workers))
            for s in LC_SEEDS for f in LC_FRACS for k in all_folds()]


def learning_stage_a(a) -> list[str]:
    return [job(f"stage_a_cv_lc{pct(f)}_s{s}",
                script("stage_a/cross_validate.py", "--train-frac", f, "--train-seed", s, "--tag",
                       f"lc{pct(f)}_s{s}", "--workers", a.workers))
            for s in LC_SEEDS for f in LC_FRACS]


PHASES = {"cache": cache, "prep": prep, "synthetic": synthetic, "image1": lambda a: image_groups("crop"),
          "surface1": lambda a: members(True), "image2a": image2a, "image2": lambda a: image_groups("canonical"),
          "image3": image3,
          "image1_alt": lambda a: image_groups("crop", ALT), "image2a_alt": lambda a: image2a(a, ALT),
          "image2_alt": lambda a: image_groups("canonical", ALT), "image3_alt": lambda a: image3(a, ALT),
          "image_adopt": image_adopt, "image_bundle": image_bundle,
          "pretrain": pretrain, "repair": repair, "surface2": lambda a: members(False),
          "surface3": surface3, "fusion": fusion, "pointnet": pointnet, "asm": asm,
          "pointnet_collect": pointnet_collect, "asm_collect": asm_collect,
          "ablation": ablation, "ablation_merge": ablation_merge,
          "learning": learning, "learning_merge": learning_merge, "learning_corr": learning_corr,
          "learning_stage_a": learning_stage_a}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--shard", type=int, default=100, help="synthetic ears per job")
    ap.add_argument("--count", type=int, default=2000, help="synthetic ears per pool")
    a = ap.parse_args(argv)
    print(f"# phase {a.phase}, written by scripts/box/jobs.py")
    for line in PHASES[a.phase](a):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
