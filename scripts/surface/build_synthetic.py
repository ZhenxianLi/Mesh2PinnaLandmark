"""Build the synthetic pool of one fold, for pretraining the surface line.

    python scripts/surface/build_synthetic.py --fold K --count N [--start I] [--components 60] [--k-eig 128]
        [--seed 0] [--workers 1] [--policy auto] [--cv-tag default] [--clamp-sigma 3] [--residual-mix 1]
        [--residual-clip 3] [--surface-noise 0.05] [--out DIR]

Synthetic ears are drawn from the shape model of the fold, each with its exact landmarks and the prior that the
fold's own stage A produces on it. The network refines a prior, so a synthetic ear is of use only with a prior
that misses the way stage A misses; a prior made by perturbing the truth would teach it to undo the perturbation
instead. Every synthetic ear therefore goes through the stage A of the fold, the fit, corrector and resampling
policy that predict a held-out ear, and its prior carries the error structure of that fit. The samples still lie
within the variation of the training ears: the pool adds density, not information (the run without it is kept,
train_member.py --skip-pretrain).

A synthetic ear, in the canonical frame of the ear cache:
  shape   coefficients of the shape model drawn with the variance of each mode, truncated where the fit clamps;
  detail  the out-of-model residual of one training registration, times --residual-mix. A pure model sample lies
          in the span the fit searches and is found far more easily than a real ear; the residual of a real ear
          is what the model cannot express. It is clipped per coordinate (--residual-clip, mm) so that a
          registration defect is not copied into synthetic ears;
  pose    the pose of one training registration, so that the ear sits where real ears sit;
  noise   Gaussian displacement of every vertex along its normal (--surface-noise, mm): model surfaces are
          smoother than scans, and the network reads curvature;
  labels  the template landmarks carried through the deformation (template embedding), exact by construction.
The mesh has the topology of the fold's template, coarser than a crop of a scan: that keeps the eigensolve
cheap, and the diffusion layers do not depend on the triangulation.

Fold honesty: everything runs inside folds.guard(K). Template, registrations, shape model, curvature prior,
corrector and resampling policy come from the training ears of fold K and are built as cross_validate.py builds
them; the residuals and poses come from the same ears. --fold -1 builds the pool of the model of all ears.
--policy auto takes the policy that a complete cross-validation (RUNS_DIR/stage_a/<cv-tag>/results.json) chose
for fold K on the other folds; for -1 the choice of train_final.py.

Sharding: sample i comes from its own random stream (seed, i), so a pool does not depend on how it was split
(the eigensolver may flip the sign of an eigenvector, which the diffusion ignores). This process makes samples
--start to --start + --count - 1 and skips those already on disk, so several processes can fill disjoint ranges
of one pool and a rerun resumes. The first process creates pool.json; every later one must record the same
settings and only raises its count. Timings and prior errors (also split along and across the contours, to
compare with the real prior) go to log_<first>_<last>.json in the pool. BLAS threads per process: P205_THREADS
(default 1); --workers makes that many ears at once, one process each.

Output: CACHE_DIR/synthetic/fold<K> (final for -1) unless --out, in the format of
pinna205.deep.data.SyntheticTensorSet.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# BLAS sizes its thread pool when numpy is first imported, so the limit is set before that import. The fit
# solves small dense systems, where threads gain nothing; throughput comes from making ears side by side.
# P205_THREADS sets the limit; without it a value already in the environment is kept, and the default is 1.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    if os.environ.get("P205_THREADS"):
        os.environ[_var] = os.environ["P205_THREADS"]
    else:
        os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from pinna205 import contours, folds, metric, pipeline, provenance, ssm, stage_a  # noqa: E402
from pinna205.config import RUNS_DIR, check_path  # noqa: E402
from pinna205.deep.data import (POOL_MANIFEST, pool_dir, write_pool_manifest,  # noqa: E402
                                write_synthetic_sample)
from pinna205.deep.operators import compute_operators  # noqa: E402
from pinna205.earset import EAR_CACHE, EarSet  # noqa: E402
from pinna205.schema import SCHEMA  # noqa: E402
from pinna205.shape import Rigid, procrustes  # noqa: E402

LOCK = "pool.lock"
VOLATILE = ("count", "code", "created")    # fields of pool.json on which the processes of one pool may differ
MAX_SAMPLES = 100_000                      # sample names have five digits


@dataclass(frozen=True)
class Sampler:
    """How a synthetic ear is drawn; with the stage A of the fold it fixes every sample."""
    seed: int = 0
    clamp_sigma: float = ssm.FitConfig.clamp_sigma   # coefficients kept within the clamp of the fit
    residual_mix: float = 1.0      # multiple of the out-of-model residual of a training registration
    residual_clip: float = 3.0     # mm per coordinate
    surface_noise: float = 0.05    # mm along the normal
    k_eig: int = 128               # eigenpairs of the operators


@dataclass
class Assets:
    """What the training ears of a fold give its synthetic ears."""
    bundle: pipeline.ModelBundle   # stage A of the fold: model, curvature prior, corrector, resampling policy
    residuals: np.ndarray          # (n_train, n_vertices, 3) out-of-model residuals of the registrations
    poses: list[Rigid]             # model frame -> pose of each training registration in the ear cache
    info: dict                     # template, training ears and the hash of the inputs, for pool.json


def inputs_id(tpl, names, vertex_sets) -> str:
    """Hash of what the shape model of a fold is built from: template, training ears and their registrations."""
    h = hashlib.sha256(stage_a.template_id(tpl).encode())
    h.update(json.dumps(list(names)).encode())
    h.update(np.ascontiguousarray(vertex_sets, np.float64).tobytes())
    return h.hexdigest()[:16]


def fold_assets(fold: int, recipe: stage_a.Recipe, policy: str = "none", workers: int = 1,
                ear_cache=None) -> Assets:
    """Stage A of the fold, built from its training ears as cross_validate.py builds it, with the residuals and
    poses of the same ears. Runs inside the fold guard: reading a label of the held-out fold raises FoldLeak."""
    with stage_a.fold_guard(fold) as guard:
        names = stage_a.training_ears(fold)
        tpl = stage_a.load_template(fold)
        vertex_sets = stage_a.load_registrations(fold, names, tpl)
        ears = EarSet(ear_cache or EAR_CACHE, ears=names)
        bundle = stage_a.build_model(tpl, vertex_sets, recipe)
        fits = stage_a.fit_ears(bundle, list(ears), workers)
        stage_a.add_corrector(bundle, list(ears), fits, vertex_sets, recipe)
        bundle.resampler = contours.Resampler.fit(policy, ears.landmarks() if policy == "learned" else None)
        # the pose of every training registration, and what remains of it in the model frame once the model
        # has explained what it can
        model = bundle.model
        poses = [procrustes(model.mean, v) for v in vertex_sets]
        local = [p.inverse().apply(v) for p, v in zip(poses, vertex_sets)]
        residuals = np.stack([x - model.decode(model.encode(x)) for x in local])
    if guard is not None and not guard.touched <= set(names):
        raise folds.FoldLeak(f"fold {fold}: labels outside the training ears were read")
    info = {"template": tpl.ear, "template_id": stage_a.template_id(tpl),
            "inputs": inputs_id(tpl, names, vertex_sets), "train_ears": len(names),
            "vertices": model.n_vertices}
    return Assets(bundle, residuals, poses, info)


def draw_ear(assets: Assets, sampler: Sampler, index: int) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Synthetic ear `index` in the frame of the ear cache, and its exact landmarks.

    The random numbers come from the stream (seed, index) and are drawn in a fixed order whatever the settings,
    so a sample does not depend on the other samples, and two pools that differ in one setting differ only by
    it.
    """
    rng = np.random.default_rng([sampler.seed, index])
    model = assets.bundle.model
    z = np.clip(rng.standard_normal(model.n_components), -sampler.clamp_sigma, sampler.clamp_sigma)
    detail = assets.residuals[rng.integers(len(assets.residuals))]
    pose = assets.poses[rng.integers(len(assets.poses))]
    noise = rng.standard_normal((model.n_vertices, 1))
    shape = model.decode(z * np.sqrt(np.maximum(model.variance, 1e-12)))
    shape = shape + sampler.residual_mix * np.clip(detail, -sampler.residual_clip, sampler.residual_clip)
    v = pose.apply(shape)
    if sampler.surface_noise > 0:
        v = v + sampler.surface_noise * noise * trimesh.Trimesh(v, model.faces, process=False).vertex_normals
    return trimesh.Trimesh(vertices=v, faces=model.faces, process=False), assets.bundle.template.transfer(v)


def make_sample(assets: Assets, sampler: Sampler, index: int):
    """(operators, landmarks, prior, statistics) of synthetic ear `index`; the prior is the prediction of the
    fold's stage A, made as for a held-out ear."""
    t0 = time.perf_counter()
    mesh, landmarks = draw_ear(assets, sampler, index)
    t1 = time.perf_counter()
    op = compute_operators(mesh, k_eig=sampler.k_eig)
    t2 = time.perf_counter()
    prior = pipeline.predict_ear(assets.bundle, mesh, op.curvature)
    t3 = time.perf_counter()
    if not (np.isfinite(prior).all() and np.isfinite(op.eigenvectors).all()):
        raise FloatingPointError(f"sample {index}: non-finite prior or eigenvectors")
    along, across = metric.along_across(prior, landmarks)
    stats = {"index": int(index), "prior_mm": float(metric.ear_errors(prior, landmarks)),
             "along_mm": float(along.mean()), "across_mm": float(across.mean()), "draw_s": t1 - t0,
             "operators_s": t2 - t1, "fit_s": t3 - t2}
    return op, landmarks, prior, stats


def sample_path(out, index: int) -> Path:
    return Path(out) / f"s{index:05d}.npz"


def write_sample(out, assets: Assets, sampler: Sampler, index: int) -> dict:
    t0 = time.perf_counter()
    op, landmarks, prior, stats = make_sample(assets, sampler, index)
    write_synthetic_sample(sample_path(out, index), op, landmarks, prior)
    return {**stats, "seconds": time.perf_counter() - t0}


def means(stats: list[dict]) -> dict:
    keys = ("prior_mm", "along_mm", "across_mm", "draw_s", "operators_s", "fit_s", "seconds")
    return {k: float(np.mean([s[k] for s in stats])) for k in keys} if stats else {}


_WORKER: dict = {}


def _init_worker(parts: dict, residuals, poses, info, sampler: Sampler, out: str) -> None:
    _WORKER.update(assets=Assets(pipeline.ModelBundle.from_arrays(parts), residuals, poses, info),
                   sampler=sampler, out=Path(out))


def _work(index: int) -> dict:
    return write_sample(_WORKER["out"], _WORKER["assets"], _WORKER["sampler"], index)


def build(out, assets: Assets, sampler: Sampler, indices, workers: int = 1) -> tuple[list[dict], list[int]]:
    """Write the samples at `indices` that are not on disk yet; returns (statistics of the samples made, failed
    indices). The workers make whole samples and read no label."""
    todo = [i for i in indices if not sample_path(out, i).exists()]
    stats, failed, t0 = [], [], time.time()
    every = max(1, min(25, len(todo) // 10))

    def finished(index: int, result) -> None:
        if isinstance(result, Exception):
            failed.append(index)
            print(f"  sample {index} failed: {type(result).__name__}: {result}", flush=True)
        else:
            stats.append(result)
        n = len(stats) + len(failed)
        if stats and (n % every == 0 or n == len(todo)):
            m, spent = means(stats), time.time() - t0
            print(f"  {n}/{len(todo)}  prior {m['prior_mm']:.3f} mm  per ear: fit {m['fit_s']:.2f} s, "
                  f"operators {m['operators_s']:.2f} s, all {m['seconds']:.2f} s  ({spent:.0f} s, about "
                  f"{(len(todo) - n) * spent / n / 60:.0f} min left)", flush=True)

    if workers <= 1:
        for i in todo:
            try:
                result = write_sample(out, assets, sampler, i)
            except Exception as exc:  # noqa: BLE001 - report every sample, fail at the end
                result = exc
            finished(i, result)
        return stats, failed
    init = (assets.bundle.to_arrays(), assets.residuals, assets.poses, assets.info, sampler, str(out))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                             initargs=init) as pool:
        jobs = {pool.submit(_work, i): i for i in todo}
        for job in as_completed(jobs):
            try:
                result = job.result()
            except Exception as exc:  # noqa: BLE001 - report every sample, fail at the end
                result = exc
            finished(jobs[job], result)
    return stats, failed


@contextlib.contextmanager
def pool_lock(out: Path):
    """Exclusive lock of a pool directory while its pool.json is created or extended."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def pool_info(recipe: stage_a.Recipe, policy: str, sampler: Sampler, assets: Assets) -> dict:
    """The fields of pool.json besides schema, fold, count and k_eig."""
    s = {k: v for k, v in asdict(sampler).items() if k != "k_eig"}
    return {"components": recipe.components, **s, "policy": policy, "recipe": asdict(recipe), **assets.info,
            "code": provenance.code_version(), "created": provenance.now()}


def open_pool(out: Path, fold: int, stop: int, k_eig: int, info: dict) -> dict:
    """Create pool.json, or check that the existing one records the same settings and raise its count to `stop`;
    returns the manifest in force. A pool with other settings is refused: it would mix two kinds of sample."""
    path = out / POOL_MANIFEST
    key = None if fold < 0 else fold
    with pool_lock(out):
        if not path.exists():
            write_pool_manifest(out, key, stop, k_eig, **info)
            return json.loads(path.read_text())
        doc = json.loads(path.read_text())
        mine = json.loads(json.dumps({"schema": SCHEMA.name, "fold": fold, "k_eig": k_eig, **info}))
        differ = sorted(k for k in set(doc) | set(mine) if k not in VOLATILE and doc.get(k) != mine.get(k))
        if differ:
            raise SystemExit(f"{path} records other settings ({', '.join(differ)}); use another --out")
        if doc.get("code") != info["code"]:
            print(f"note: {path} was created by code {doc.get('code')}, this is {info['code']}", flush=True)
        if int(doc["count"]) < stop:
            rest = {k: v for k, v in doc.items() if k not in ("schema", "fold", "count", "k_eig")}
            write_pool_manifest(out, key, stop, k_eig, **rest)
            doc["count"] = stop
        return doc


def read_cv(tag: str) -> dict | None:
    """results.json of a complete stage-A cross-validation (all folds, no --limit), or None."""
    path = RUNS_DIR / "stage_a" / tag / "results.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    complete = sorted(r.get("folds", [])) == list(range(folds.n_folds())) and not r.get("limit")
    return r if complete and r.get("schema") == SCHEMA.name else None


def cv_policy(fold: int, results: dict) -> str:
    """The resampling policy of fold `fold`: lowest out-of-fold error over the ears of the other folds, as
    cross_validate.py chooses it (all folds for -1, as train_final.py does)."""
    per_ear = results["per_ear"]
    errors = {p: per_ear[f"corrected/{p}"] for p in contours.POLICIES}
    return stage_a.choose_policy(fold, errors, per_ear["fold"])


def real_prior_mm(fold: int, results: dict, policy: str) -> float:
    """Out-of-fold error of stage A on the training ears of `fold` (all ears for -1): what the synthetic priors
    are meant to resemble."""
    per_ear = results["per_ear"]
    e, f = np.asarray(per_ear[f"corrected/{policy}"], float), np.asarray(per_ear["fold"])
    return float(e[f != fold].mean())


def parser() -> argparse.ArgumentParser:
    base, s = stage_a.Recipe(), Sampler()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, required=True, help="0 to 4, or -1 for all ears")
    ap.add_argument("--count", type=int, required=True, help="samples made by this process, from --start on")
    ap.add_argument("--start", type=int, default=0, help="index of the first sample of this process")
    ap.add_argument("--components", type=int, default=base.components)
    ap.add_argument("--k-eig", type=int, default=s.k_eig)
    ap.add_argument("--seed", type=int, default=s.seed)
    ap.add_argument("--workers", type=int, default=1, help="ears made at once, one process each")
    ap.add_argument("--policy", choices=("auto", *contours.POLICIES), default="auto")
    ap.add_argument("--cv-tag", default="default", help="cross-validation whose choice --policy auto takes")
    ap.add_argument("--clamp-sigma", type=float, default=s.clamp_sigma)
    ap.add_argument("--residual-mix", type=float, default=s.residual_mix, help="0: pure model samples")
    ap.add_argument("--residual-clip", type=float, default=s.residual_clip, help="mm")
    ap.add_argument("--surface-noise", type=float, default=s.surface_noise, help="mm along the normal")
    ap.add_argument("--out", type=Path, default=None, help="pool directory (default: the pool of the fold)")
    return ap


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if not -1 <= a.fold < folds.n_folds():
        ap.error(f"no fold {a.fold}")
    stop = a.start + a.count
    if a.start < 0 or a.count < 1 or stop > MAX_SAMPLES or a.seed < 0 or a.workers < 1:
        ap.error(f"need 0 <= --start < --start + --count <= {MAX_SAMPLES}, --seed >= 0, --workers >= 1")
    recipe = replace(stage_a.Recipe(), components=a.components)
    sampler = Sampler(seed=a.seed, clamp_sigma=a.clamp_sigma, residual_mix=a.residual_mix,
                      residual_clip=a.residual_clip, surface_noise=a.surface_noise, k_eig=a.k_eig)
    out = check_path(a.out or pool_dir(None if a.fold < 0 else a.fold))
    t0 = time.time()
    with stage_a.fold_guard(a.fold):
        cv = read_cv(a.cv_tag)
        if a.policy == "auto" and cv is None:
            ap.error(f"--policy auto needs a complete cross-validation in {RUNS_DIR / 'stage_a' / a.cv_tag}; "
                     "run scripts/stage_a/cross_validate.py or give --policy")
        policy = cv_policy(a.fold, cv) if a.policy == "auto" else a.policy
        if cv is not None and cv.get("recipe") != json.loads(json.dumps(asdict(recipe))):
            print(f"note: the cross-validation {a.cv_tag} used another stage-A recipe", flush=True)
        assets = fold_assets(a.fold, recipe, policy, a.workers)
        t_assets = time.time() - t0
        open_pool(out, a.fold, stop, sampler.k_eig, pool_info(recipe, policy, sampler, assets))
        on_disk = sum(sample_path(out, i).exists() for i in range(a.start, stop))
        print(f"fold {a.fold}: stage A from {assets.info['train_ears']} training ears (template "
              f"{assets.info['template']}, {assets.info['vertices']} vertices, {recipe.components} components, "
              f"policy {policy}) in {t_assets:.0f} s", flush=True)
        print(f"pool {out}: samples {a.start}-{stop - 1}, {on_disk} on disk already; {a.workers} worker(s), "
              f"{os.environ.get('OMP_NUM_THREADS')} BLAS thread(s) each", flush=True)
        stats, failed = build(out, assets, sampler, range(a.start, stop), a.workers)
    m = means(stats)
    real = real_prior_mm(a.fold, cv, policy) if cv is not None else None
    log = {"schema": SCHEMA.name, "fold": a.fold, "first": a.start, "last": stop - 1, "made": len(stats),
           "on_disk_before": on_disk, "failed": failed, "policy": policy, "workers": a.workers,
           "threads": os.environ.get("OMP_NUM_THREADS"), "stage_a_seconds": t_assets,
           "seconds": time.time() - t0, "mean": m, "real_prior_mm": real, "samples": stats,
           "code": provenance.code_version(), "finished": provenance.now()}
    (out / f"log_{a.start:05d}_{stop - 1:05d}.json").write_text(json.dumps(log, indent=1))
    if stats:
        ref = f"; real out-of-fold stage A on the training ears {real:.3f} mm" if real is not None else ""
        print(f"{len(stats)} synthetic ears, {m['seconds']:.2f} s each (fit {m['fit_s']:.2f} s, operators "
              f"{m['operators_s']:.2f} s); prior error {m['prior_mm']:.3f} mm (along {m['along_mm']:.3f}, "
              f"across {m['across_mm']:.3f}){ref}")
    print(f"{len(failed)} failed -> {out}" if failed else f"-> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
