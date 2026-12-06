"""Speed test of a rented machine, about 15 minutes, before the full runs: times per training step of both lines
and the GPU hours that the plan of scripts/box/jobs.py would take.

    python scripts/box/speedtest.py [--ears 12] [--epochs 2] [--steps 100] [--device cuda]

On the first --ears ears: the ear cache and the surface operators; a SMOKE prior (labels plus 1 mm noise, used
for timing only, never for a result); two surface members (the scratch head and the displacement head) trained
for --epochs on fold 0; the crop-pose view of one image group and --steps training steps of a ResUNet-34 and of
an HRNet-W32 on it. Everything goes to RUNS_DIR/smoke/speedtest/; summary.json holds the timings and the
estimate. The estimate is sequential GPU time; trainings that share the GPU (GPU_SLOTS of run_all.sh) finish
sooner when one training leaves the GPU partly idle. The view is rendered into a cache of its own and the two
image runs are moved under RUNS_DIR/smoke/speedtest/image/: the shared view cache must hold every ear, and the
steps after the training scan RUNS_DIR/image/. The ear cache and the operators are files per ear, the same for a
smoke run as for the full one, and are shared.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time

import numpy as np

from pinna205 import folds, io
from pinna205.config import REPO_ROOT, RUNS_DIR
from pinna205.earset import EarSet

import jobs                                    # scripts/box/jobs.py, the plan whose work is estimated

OUT = RUNS_DIR / "smoke" / "speedtest"
GROUP = "resunet_crop_t0_p20"
PRETRAIN_EARS, PRETRAIN_EPOCHS = 2000, 8      # synthetic pool and epochs of scripts/surface/pretrain_synthetic.py


def run(*args) -> float:
    t0 = time.time()
    subprocess.run([sys.executable, *map(str, args)], cwd=REPO_ROOT, check=True)
    return time.time() - t0


def plan_counts() -> dict:
    """Training work of the full plan of scripts/box/jobs.py: ear-steps of the surface line (members, synthetic
    pretraining, control arm, learning curves) and steps of the image line (the groups under the base recipe and
    each registered alternative, learning curves)."""
    members = json.loads((REPO_ROOT / "configs" / "surface_members.json").read_text())
    groups = json.loads((REPO_ROOT / "configs" / "image_groups.json").read_text())
    n_f, n_tr, n_all = folds.n_folds(), len(folds.split(0)[0]), len(folds.ears())
    epochs = members["recipe"]["epochs"]
    steps = groups["defaults"]["steps"]
    per_group = n_f * steps + round(steps * n_all / n_tr)
    image_lc = len(jobs.LC_SEEDS) * len(jobs.LC_FRACS) + len(jobs.LC_SEEDS) - 1
    return {"surface_ear_steps": len(members["members"]) * (n_f * n_tr + n_all) * epochs,
            "pretrain_ear_steps": (n_f + 1) * PRETRAIN_EARS * PRETRAIN_EPOCHS,
            "control_ear_steps": len(jobs.pretrained_members()) * n_f * n_tr * epochs,
            "learning_ear_steps": len(jobs.lc_surface_names()) * n_f * n_tr * epochs,
            "image_steps": (1 + len(jobs.VARIANTS)) * len(groups["groups"]) * per_group,
            "image_learning_steps": image_lc * n_f * steps,
            "hrnet_groups": sum(g.get("arch") == "hrnet_w32" for g in groups["groups"].values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ears", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ears = folds.ears()[:a.ears]
    t = {"cache_s": run("scripts/stage_a/build_cache.py", "--limit", (a.ears + 1) // 2)}
    t["operators_s_per_ear"] = run("scripts/surface/build_operators.py", "--ears", *ears) / len(ears)
    G = EarSet(ears=ears).landmarks()
    prior = OUT / "SMOKE_prior_NOT_A_RESULT.npz"
    io.save_preds(prior, ears, G + np.random.default_rng(0).normal(0, 1.0, G.shape),
                  [folds.fold_of_ear(e) for e in ears])
    for member, extra in (("canon_s0", []), ("pre_s0", ["--skip-pretrain"])):
        out = OUT / "surface" / member
        run("scripts/surface/train_member.py", "--member", member, "--fold", 0, "--ears", *ears, "--epochs",
            a.epochs, "--snap-from", 0, "--eval-every", a.epochs, "--prior", prior, "--out", out,
            "--device", a.device, *extra)
        r = json.loads((out / "fold0_results.json").read_text())
        t[f"surface_{member.split('_')[0]}_s_per_ear_step"] = r["seconds_per_ear_step"]
    views = OUT / "views"
    t["views_s"] = run("scripts/image/build_views.py", "--groups", GROUP, "--ears", ",".join(ears), "--force",
                       "--views-dir", views)
    (OUT / "image").mkdir(parents=True, exist_ok=True)
    for tag, sets in (("resunet", []), ("hrnet", ["arch=hrnet_w32", "lr=0.001"])):
        secs = run("scripts/image/train_group.py", GROUP, "--folds", 0, "--tag", f"speedtest_{tag}",
                   "--device", a.device, "--views-dir", views, "--set", f"steps={a.steps}", *sets, "--force")
        made = RUNS_DIR / "image" / f"{GROUP}_speedtest_{tag}"
        r = json.loads((made / "results.json").read_text())
        t[f"image_{tag}_s_per_step"] = 60 * r["folds"]["0"]["minutes"] / max(1, r["folds"]["0"]["steps"])
        t[f"image_{tag}_wall_s"] = secs
        shutil.rmtree(OUT / "image" / made.name, ignore_errors=True)
        shutil.move(str(made), str(OUT / "image" / made.name))
    c = plan_counts()
    per_ear_step = np.mean([t["surface_canon_s_per_ear_step"], t["surface_pre_s_per_ear_step"]])
    surface_s = (c["surface_ear_steps"] + c["pretrain_ear_steps"] + c["control_ear_steps"]
                 + c["learning_ear_steps"]) * per_ear_step
    hr = c["hrnet_groups"] / len(json.loads((REPO_ROOT / "configs" / "image_groups.json").read_text())["groups"])
    image_s = (c["image_steps"] * ((1 - hr) * t["image_resunet_s_per_step"] + hr * t["image_hrnet_s_per_step"])
               + c["image_learning_steps"] * t["image_resunet_s_per_step"])
    summary = {"timings": t, "plan": c, "estimate_gpu_hours": {"surface": surface_s / 3600, "image": image_s / 3600,
                                                               "total": (surface_s + image_s) / 3600},
               "device": a.device, "ears": len(ears)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
