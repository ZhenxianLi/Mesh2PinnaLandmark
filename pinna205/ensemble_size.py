"""Ensemble size: the out-of-fold error of a combination as sources are added in random orders, the size at
which one more source stops paying (experiments/REGISTRY.md), and the single-model rows.

The analysis is the same for both lines. A source is a member of the surface line (a family and a seed) or a
view group of the image line (a family of its own). `combine(subset)` returns the out-of-fold combined points
(n_ears, n_landmarks, 3) of the sources at the positions `subset`; it runs the combination and post-processing
of the line on that subset and estimates everything it needs for fold k inside folds.guard(k). Labels enter
this module only to score points that are already combined.

Orders. R orders are drawn for each kind, independently from one seed (an order may repeat when few exist):
  blocks   seeds within a family first: a random order of the families and, within each family, a random
           order of its members; all members of a family come before the next family.
  rounds   families first: the same draws taken round by round; round r adds the r-th member of every family
           in the family order, so one seed of every family comes before a second seed of any.
  random   a uniform random permutation of the sources, families ignored. This is the order of the image line,
           where every group is a family of its own (there all three kinds are uniform permutations).
Order o of blocks and order o of rounds come from the same draws, so the two kinds are compared on the same
members; both start with the same source and end with the full set.

Curve. For order o and size k = 1..N (N sources) the subset is the first k sources of the order. Its error
for subject j, e_ok(j), is the distance averaged over the landmarks and the subject's ears. The curve of the
order is c_ok = mean_j e_ok(j). The curve of the kind is the mean over its orders, m_k = mean_o c_ok; since
both means are plain averages, m_k is also the mean over subjects of the order-averaged subject errors
e_k(j) = mean_o e_ok(j). With both ears of every subject present it equals the mean over ears.

Interval and knee. The interval at size k is the 95 % percentile interval of the mean of e_k(j) under the
subject bootstrap of metric.bootstrap (10,000 resamples, seed 0); h_k is half its width. It says how well the
mean error at size k is known from the subjects at hand once the choice of members is averaged out. The knee is
the smallest k < N at which one more source gains less than that half width, m_k - m_(k+1) < h_k, and N when
no step does. The paired interval of every gain (subject bootstrap of e_k(j) - e_(k+1)(j)) is reported as well;
the rule does not use it.

Single models: every source alone, as it was predicted and as a subset of one (the combination and
post-processing of the line applied to it, the size-1 point of the curves); per family the mean and the range
over its members.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import metric

ORDER_KINDS = ("blocks", "rounds", "random")
LEVEL = 0.95


def family_members(families: Sequence[str]) -> list[list[int]]:
    """Positions of the sources of every family, families in the order of their first source."""
    out: dict[str, list[int]] = {}
    for i, f in enumerate(families):
        out.setdefault(str(f), []).append(i)
    return list(out.values())


def random_orders(families: Sequence[str], n_orders: int, kind: str, seed: int = 0) -> list[tuple[int, ...]]:
    """`n_orders` orders of the positions 0..N-1 of the sources, of one kind; the seed fixes them."""
    if kind not in ORDER_KINDS:
        raise ValueError(f"kind must be one of {ORDER_KINDS}, not {kind!r}")
    if n_orders < 1 or not len(families):
        raise ValueError(f"{n_orders} orders of {len(families)} sources")
    groups = family_members(families)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_orders):
        if kind == "random":
            out.append(tuple(int(i) for i in rng.permutation(len(families))))
            continue
        fam = rng.permutation(len(groups))
        seeds = [[g[j] for j in rng.permutation(len(g))] for g in groups]
        if kind == "blocks":
            order = [i for f in fam for i in seeds[f]]
        else:
            order = [seeds[f][r] for r in range(max(map(len, seeds))) for f in fam if r < len(seeds[f])]
        out.append(tuple(int(i) for i in order))
    return out


def knee(mean, half) -> int:
    """Smallest size k (1-based) at which one more source gains less than the half width at k:
    mean[k-1] - mean[k] < half[k-1]; the largest size when no step does."""
    mean, half = np.asarray(mean, float), np.asarray(half, float)
    if mean.shape != half.shape or mean.ndim != 1 or not len(mean):
        raise ValueError(f"mean {mean.shape} and half widths {half.shape}")
    for k in range(1, len(mean)):
        if mean[k - 1] - mean[k] < half[k - 1]:
            return k
    return len(mean)


POSTHOC_GAINS = (0.005, 0.01)       # mm; thresholds of the post-hoc knees, not registered


def gain_knee(mean, threshold: float) -> int:
    """Smallest size k (1-based) at which one more source gains less than `threshold` mm; the largest size when
    no step does. A descriptive, post-hoc reading of the curve: the registered rule is `knee`."""
    mean = np.asarray(mean, float)
    if mean.ndim != 1 or not len(mean):
        raise ValueError(f"mean {mean.shape}")
    for k in range(1, len(mean)):
        if mean[k - 1] - mean[k] < threshold:
            return k
    return len(mean)


_ACTIVE = None        # the scorer whose subsets the worker processes combine; they inherit it by fork


def _compute(key: tuple[int, ...]) -> tuple[np.ndarray, float]:
    return _ACTIVE.compute(key)


class SubsetScorer:
    """Per-ear errors of the combination of a subset of the sources; every subset is combined once.

    Subsets are keyed by their sorted positions, so the combination never depends on the order in which a subset
    was reached. With `cache_dir` the errors of every subset are also written there, one file per subset named
    after its sources, and read back by a later run: an interrupted analysis resumes. The caller makes the
    directory specific to the inputs and settings.
    """

    def __init__(self, combine: Callable[[tuple[int, ...]], np.ndarray], labels, ears: Sequence[str],
                 names: Sequence[str], cache_dir=None, log: Callable[[str], None] | None = None) -> None:
        self.combine = combine
        self.labels = np.asarray(labels, float)
        self.ears = [str(e) for e in ears]
        self.names = [str(n) for n in names]
        if len(self.labels) != len(self.ears) or len(set(self.names)) != len(self.names):
            raise ValueError("one label per ear and distinct source names are needed")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.log = log or (lambda message: None)
        self.memo: dict[tuple[int, ...], np.ndarray] = {}
        self.timings: list[tuple[int, float]] = []       # (size, seconds) of every subset combined in this run
        self.loaded = 0

    def key(self, subset) -> tuple[int, ...]:
        k = tuple(sorted({int(i) for i in subset}))
        if not k or k[0] < 0 or k[-1] >= len(self.names):
            raise ValueError(f"subset {subset} of {len(self.names)} sources")
        return k

    def _file(self, key: tuple[int, ...]) -> Path:
        digest = hashlib.sha256("\n".join(self.names[i] for i in key).encode()).hexdigest()[:24]
        return self.cache_dir / f"{digest}.npz"

    def _load(self, key: tuple[int, ...]) -> np.ndarray | None:
        if self.cache_dir is None or not self._file(key).exists():
            return None
        with np.load(self._file(key)) as z:
            if ([str(s) for s in z["sources"]] != [self.names[i] for i in key]
                    or [str(e) for e in z["ears"]] != self.ears):
                return None
            return np.asarray(z["errors"], float)

    def _save(self, key: tuple[int, ...], errors: np.ndarray, seconds: float) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._file(key)
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez(tmp, sources=np.array([self.names[i] for i in key]), ears=np.array(self.ears), errors=errors,
                 seconds=seconds)
        os.replace(tmp, path)          # a file is complete or absent

    def cached(self, key: tuple[int, ...]) -> np.ndarray | None:
        """Errors of a subset from memory or from the cache directory; None if it has not been combined."""
        if key in self.memo:
            return self.memo[key]
        errors = self._load(key)
        if errors is not None:
            self.loaded += 1
            self.memo[key] = errors
        return errors

    def compute(self, key: tuple[int, ...]) -> tuple[np.ndarray, float]:
        """Combine and score one subset, without the caches (a worker process runs this)."""
        t0 = time.perf_counter()
        points = np.asarray(self.combine(key), float)
        if points.shape != self.labels.shape or not np.isfinite(points).all():
            raise ValueError(f"combination of {[self.names[i] for i in key]}: points {points.shape} with "
                             f"{int((~np.isfinite(points)).sum())} non-finite values")
        return metric.ear_errors(points, self.labels), time.perf_counter() - t0

    def record(self, key: tuple[int, ...], errors: np.ndarray, seconds: float) -> None:
        self.timings.append((len(key), seconds))
        self._save(key, errors, seconds)
        self.memo[key] = errors
        self.log(f"  subset of {len(key)} combined in {seconds:.1f} s ({len(self.timings)} combined, "
                 f"{self.loaded} read back)")

    def __call__(self, subset) -> np.ndarray:
        """Error of every ear (n_ears,), mm, for the combination of the sources at positions `subset`."""
        key = self.key(subset)
        errors = self.cached(key)
        if errors is None:
            errors, seconds = self.compute(key)
            self.record(key, errors, seconds)
        return errors

    def prefetch(self, subsets, workers: int = 1) -> None:
        """Combine every subset not yet known, the largest first, in `workers` forked processes.

        A subset is combined the same way in any process, so the results do not depend on `workers`; each is
        recorded, and written to the cache directory, as soon as it is done.
        """
        global _ACTIVE
        todo = [k for k in sorted({self.key(s) for s in subsets}, key=lambda k: (-len(k), k))
                if self.cached(k) is None]
        if workers <= 1 or len(todo) < 2 or "fork" not in mp.get_all_start_methods():
            for k in todo:
                self(k)
            return
        _ACTIVE = self
        pool = ProcessPoolExecutor(min(workers, len(todo)), mp_context=mp.get_context("fork"))
        try:
            jobs = {pool.submit(_compute, k): k for k in todo}
            for job in as_completed(jobs):
                self.record(jobs[job], *job.result())
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            _ACTIVE = None
        pool.shutdown()

    def subject_errors(self, subset) -> np.ndarray:
        """Error of every subject (mean of its ears), subjects sorted by number."""
        return metric.subject_means(self(subset), self.ears)[1]

    def timing(self) -> dict:
        sizes = sorted({s for s, _ in self.timings})
        return {"combined": len(self.timings), "read_back": self.loaded,
                "seconds": round(float(sum(t for _, t in self.timings)), 2),
                "mean_seconds_by_size": {str(s): round(float(np.mean([t for z, t in self.timings if z == s])), 3)
                                         for s in sizes}}


def order_errors(orders: Sequence[Sequence[int]], scorer: SubsetScorer) -> np.ndarray:
    """e[o, k-1, j]: error of subject j for the first k sources of order o, (R, N, n_subjects)."""
    return np.stack([np.stack([scorer.subject_errors(order[:k]) for k in range(1, len(order) + 1)])
                     for order in orders])


def summarize_curve(E, level: float = LEVEL, n_boot: int = metric.N_BOOT, seed: int = metric.SEED) -> dict:
    """Mean curve over the orders, its intervals and half widths, gains and knee, from e (R, N, n_subjects)."""
    E = np.asarray(E, float)
    curves = E.mean(axis=2)                   # (R, N): c_ok
    avg = E.mean(axis=0)                      # (N, n_subjects): e_k(j)
    mean = avg.mean(axis=1)                   # m_k
    ci = [metric.bootstrap(a, level, n_boot, seed) for a in avg]
    half = np.array([(hi - lo) / 2 for lo, hi in ci])
    gain_ci = [metric.bootstrap(avg[k] - avg[k + 1], level, n_boot, seed) for k in range(len(avg) - 1)]
    return {"sizes": list(range(1, len(mean) + 1)), "curves_mm": curves.tolist(), "mean_mm": mean.tolist(),
            "ci_mm": [list(c) for c in ci], "half_width_mm": half.tolist(),
            "gain_mm": (mean[:-1] - mean[1:]).tolist(), "gain_ci_mm": [list(c) for c in gain_ci],
            "min_mm": curves.min(axis=0).tolist(), "max_mm": curves.max(axis=0).tolist(),
            "knee": knee(mean, half),
            "knee_posthoc_gain_mm": {f"{t:g}": gain_knee(mean, t) for t in POSTHOC_GAINS}}


def family_rows(names: Sequence[str], families: Sequence[str], errors: dict[str, float]) -> dict:
    """Per family: the error of each of its members, their mean and their range."""
    rows: dict[str, dict] = {}
    for n, f in zip(names, families):
        rows.setdefault(str(f), {"members": {}})["members"][str(n)] = float(errors[n])
    for r in rows.values():
        v = np.array(list(r["members"].values()))
        r.update(n=len(v), mean_mm=float(v.mean()), min_mm=float(v.min()), max_mm=float(v.max()))
    return rows


def analyse(names: Sequence[str], families: Sequence[str], scorer: SubsetScorer, kinds: Sequence[str],
            n_orders: int, seed: int = 0, preds=None, workers: int = 1, level: float = LEVEL,
            n_boot: int = metric.N_BOOT, boot_seed: int = metric.SEED, log: Callable[[str], None] = print) -> dict:
    """Curves of every kind of order, their knees, and the single-model rows.

    The distinct subsets of all orders and every single source are combined first (in `workers` processes);
    `preds` (N, n_ears, n_landmarks, 3), the predictions of the sources as they are, adds the single-model rows
    before combination.
    """
    names, families = [str(n) for n in names], [str(f) for f in families]
    if len(names) != len(families) or names != scorer.names:
        raise ValueError("the sources of the scorer and the names given differ")
    orders = {kind: random_orders(families, n_orders, kind, seed) for kind in kinds}
    subsets = {scorer.key(o[:k]) for drawn in orders.values() for o in drawn for k in range(1, len(o) + 1)}
    subsets |= {(i,) for i in range(len(names))}
    log(f"{len(names)} sources, {n_orders} orders of each kind ({', '.join(kinds)}): {len(subsets)} distinct "
        f"subsets")
    scorer.prefetch(subsets, workers)
    out: dict = {"kinds": {}}
    for kind, drawn in orders.items():
        s = summarize_curve(order_errors(drawn, scorer), level, n_boot, boot_seed)
        out["kinds"][kind] = {"orders": [[names[i] for i in o] for o in drawn], **s}
        log(f"{kind}: mean curve " + " ".join(f"{m:.3f}" for m in s["mean_mm"]) + f" mm; knee {s['knee']}")
    single = {n: float(scorer.subject_errors([i]).mean()) for i, n in enumerate(names)}
    out["single_model"] = {"combined": family_rows(names, families, single)}
    if preds is not None:
        raw = {n: float(metric.subject_means(metric.ear_errors(p, scorer.labels), scorer.ears)[1].mean())
               for n, p in zip(names, preds)}
        out["single_model"]["as_predicted"] = family_rows(names, families, raw)
    out["timing"] = scorer.timing()
    return out
