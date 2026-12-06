"""Crop every included ear into the ear cache (canonical frame, one npz per ear).

    python scripts/stage_a/build_cache.py [--workers N] [--limit N] [--force]

Each head is loaded once for both of its ears. --limit keeps the first N subjects (smoke tests).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from pinna205 import earset, folds, io


def process(subject: str, force: bool) -> tuple[str, list[int]]:
    ears = [f"{subject}_{side}" for side in ("left", "right")]
    todo = [e for e in ears if force or not earset.cache_path(e).exists()]
    if not todo:
        return subject, []
    head = io.load_head(subject)
    return subject, [earset.write_ear(e, head) for e in todo]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    subjects = folds.subjects()[:a.limit] if a.limit else folds.subjects()
    print(f"{len(subjects)} subjects -> {earset.EAR_CACHE}", flush=True)
    t0, sizes, failed = time.time(), [], 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = {pool.submit(process, s, a.force): s for s in subjects}
        for job in as_completed(jobs):
            try:
                _, n = job.result()
                sizes += n
            except Exception as exc:  # noqa: BLE001 - report every subject, fail at the end
                failed += 1
                print(f"  {jobs[job]} failed: {type(exc).__name__}: {exc}", flush=True)
    if sizes:
        print(f"{len(sizes)} ears written in {time.time() - t0:.0f} s; vertices per ear: min {min(sizes)}, "
              f"median {sorted(sizes)[len(sizes) // 2]}, max {max(sizes)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
