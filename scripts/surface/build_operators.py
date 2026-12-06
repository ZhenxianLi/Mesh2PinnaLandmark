"""Compute the DiffusionNet operators of every cached ear into CACHE_DIR/operators (one npz per ear).

    python scripts/surface/build_operators.py [--k 128] [--workers 4] [--limit N] [--ears E ...] [--force]

The Laplacian eigensolve is the expensive part of a forward pass on a new mesh, so it is done once here, in
parallel, and shared by every member and fold. An ear whose file already holds at least --k eigenpairs is
skipped. --limit keeps the first N ears of the benchmark (smoke tests). BLAS threads per worker: --threads.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from pinna205 import earset, folds
from pinna205.deep.data import OPS_DIR
from pinna205.deep.operators import compute_operators


def stored_k(path) -> int:
    try:
        with np.load(path) as d:
            return len(d["eigenvalues"])
    except (OSError, ValueError, KeyError):
        return -1


def work(ear: str, k: int, force: bool) -> tuple[str, int, float]:
    path = OPS_DIR / f"{ear}.npz"
    mesh = earset.CachedEar(ear, earset.cache_path(ear)).mesh
    if not force and stored_k(path) >= min(k, len(mesh.vertices) - 2):
        return ear, len(mesh.vertices), 0.0
    t0 = time.time()
    compute_operators(mesh, k_eig=k).save(path)
    return ear, len(mesh.vertices), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="BLAS threads per worker")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ears", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(a.threads)        # read by the spawned workers when they import numpy
    ears = a.ears or folds.ears()
    ears = ears[:a.limit] if a.limit else ears
    missing = [e for e in ears if not earset.cache_path(e).exists()]
    if missing:
        print(f"{len(missing)} ears missing from the ear cache (first {missing[0]}); run "
              "scripts/stage_a/build_cache.py")
        return 1
    OPS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(ears)} ears -> {OPS_DIR} (k {a.k}, {a.workers} workers)", flush=True)
    t0, times, sizes, failed = time.time(), [], [], 0
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(work, e, a.k, a.force): e for e in ears}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                ear, n, dt = job.result()
            except Exception as exc:  # noqa: BLE001 - report every ear, fail at the end
                failed += 1
                print(f"  {jobs[job]} failed: {type(exc).__name__}: {exc}", flush=True)
                continue
            sizes.append(n)
            if dt > 0:
                times.append(dt)
                print(f"  [{done}/{len(ears)}] {ear}: {n} vertices, {dt:.1f} s", flush=True)
    if times:
        print(f"computed {len(times)} ears in {time.time() - t0:.0f} s; per ear: median "
              f"{np.median(times):.1f} s, max {max(times):.1f} s; vertices: min {min(sizes)}, "
              f"median {int(np.median(sizes))}, max {max(sizes)}")
    print(f"{len(sizes) - len(times)} ears already had their operators")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
