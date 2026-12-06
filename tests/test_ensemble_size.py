import numpy as np
import pytest

from pinna205 import ensemble_size as es
from pinna205 import folds
from pinna205.schema import SCHEMA

L = SCHEMA.n_landmarks
CHI3 = np.sqrt(8 / np.pi)          # mean length of a standard normal vector in 3D


def families_of(n_families=6, seeds=3):
    return [f"f{f}" for f in range(n_families) for _ in range(seeds)]


def runs(seq):
    """Consecutive runs of equal values."""
    out = [[seq[0]]]
    for v in seq[1:]:
        if v == out[-1][-1]:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def test_orders_keep_seeds_of_a_family_together_or_go_round_the_families():
    fam = families_of() + ["odd", "odd"]                     # a family with one seed fewer
    blocks = es.random_orders(fam, 20, "blocks", seed=0)
    rounds = es.random_orders(fam, 20, "rounds", seed=0)
    for b, r in zip(blocks, rounds):
        assert sorted(b) == sorted(r) == list(range(len(fam)))
        # blocks: all seeds of a family before the next family
        seq = [fam[i] for i in b]
        assert len(runs(seq)) == len(set(fam)) and all(len(set(x)) == 1 for x in runs(seq))
        # rounds: one seed of every family before a second seed of any, the family order kept in every round
        seq = [fam[i] for i in r]
        first = seq[:len(set(fam))]
        assert sorted(first) == sorted(set(fam))
        assert seq[len(first):2 * len(first)] == first and seq[2 * len(first):] == [f for f in first if f != "odd"]
        # the same draws: the same family order and, within a family, the same seed order
        assert [f for f, _ in groupby_first(seq)] == [f for f, _ in groupby_first([fam[i] for i in b])]
        for f in set(fam):
            assert [i for i in b if fam[i] == f] == [i for i in r if fam[i] == f]
    assert len({o[:3] for o in blocks}) > 1                  # the orders differ from one draw to the next


def groupby_first(seq):
    seen = {}
    for i, v in enumerate(seq):
        seen.setdefault(v, i)
    return sorted(seen.items(), key=lambda x: x[1])


def test_orders_are_fixed_by_the_seed():
    fam = families_of()
    for kind in es.ORDER_KINDS:
        a = es.random_orders(fam, 5, kind, seed=3)
        assert a == es.random_orders(fam, 5, kind, seed=3) != es.random_orders(fam, 5, kind, seed=4)
        assert all(sorted(o) == list(range(len(fam))) for o in a)
    with pytest.raises(ValueError):
        es.random_orders(fam, 1, "families")
    with pytest.raises(ValueError):
        es.random_orders(fam, 0, "random")
    # groups of the image line are families of their own: every kind is a permutation of them
    assert len({o for o in es.random_orders([f"g{i}" for i in range(4)], 50, "random")}) > 10


def test_knee_on_hand_made_curves():
    assert es.knee([10, 8, 7, 6.9, 6.85], [0.5] * 5) == 3            # 7 -> 6.9 gains 0.1 < 0.5
    assert es.knee([10, 8, 6, 4], [0.5] * 4) == 4                    # every step pays: the largest size
    assert es.knee([3.0, 2.5, 2.0], [0.5] * 3) == 3                  # a gain equal to the half width pays
    assert es.knee([5.0, 5.2, 4.0], [0.1] * 3) == 1                  # a member that makes it worse
    assert es.knee([4.0, 3.5, 3.4], [0.6, 0.05, 0.05]) == 1          # the half width at k, not at k + 1
    assert es.knee([4.0, 3.5, 3.4], [0.4, 0.05, 0.05]) == 3
    assert es.knee([2.0], [0.1]) == 1
    with pytest.raises(ValueError):
        es.knee([1.0, 0.9], [0.1])
    # post-hoc knee on a fixed gain: the first step that gains less than the threshold
    assert es.gain_knee([10, 8, 7, 6.9, 6.85], 0.05) == 5
    assert es.gain_knee([10, 8, 7, 6.9, 6.85], 0.2) == 3
    assert es.gain_knee([10, 8, 6, 4], 0.5) == 4
    assert es.gain_knee([5.0, 5.2, 4.0], 0.1) == 1
    with pytest.raises(ValueError):
        es.gain_knee([[1.0]], 0.1)


def reader(labels, reads=None):
    """Label reader that reports to the fold guard, as the readers of pinna205 do, and logs the guards active."""
    def label_of(ear):
        if reads is not None:
            reads.append((tuple(g.fold for g in folds._GUARDS), ear))
        folds.label_access(ear)                     # raises FoldLeak for an ear of the guarded fold
        return labels[ear]
    return label_of


def weighted_mean(S, ears, label_of):
    """Fold-honest combination: inverse mean squared error weights estimated inside folds.guard(k)."""
    fold = np.array([folds.fold_of_ear(e) for e in ears])

    def combine(subset):
        X = S[list(subset)]
        out = np.full(X.shape[1:], np.nan)
        for k in sorted(set(fold.tolist())):
            tr = np.flatnonzero(fold != k)
            with folds.guard(k):
                G = np.stack([label_of(ears[i]) for i in tr])
                w = 1.0 / ((X[:, tr] - G) ** 2).mean(axis=(1, 2, 3))
            out[fold == k] = np.tensordot(w / w.sum(), X[:, fold == k], axes=1)
        return out
    return combine


def synthetic(fam, tau, sigma, seed=0):
    """Labels of every ear and sources = label + an error shared by the family (sd tau) + their own (sd sigma)."""
    rng = np.random.default_rng(seed)
    ears = folds.ears()
    G = rng.normal(scale=10.0, size=(len(ears), L, 3))
    shared = {f: rng.normal(scale=tau, size=G.shape) for f in sorted(set(fam))}
    S = np.stack([G + shared[f] + rng.normal(scale=sigma, size=G.shape) for f in fam])
    return ears, dict(zip(ears, G)), G, S


def expected(counts, tau, sigma):
    """Mean error of the plain mean of a subset with `counts` members per family."""
    k = sum(counts)
    return CHI3 * np.sqrt(tau ** 2 * sum((c / k) ** 2 for c in counts) + sigma ** 2 / k)


def test_independent_sources_fall_like_one_over_root_k():
    fam = [f"g{i}" for i in range(8)]
    ears, labels, G, S = synthetic(fam, tau=0.0, sigma=1.0)
    scorer = es.SubsetScorer(weighted_mean(S, ears, reader(labels)), G, ears, fam)
    doc = es.analyse(fam, fam, scorer, ["random"], n_orders=4, seed=0, preds=S, log=lambda m: None)
    c = doc["kinds"]["random"]
    k = np.arange(1, 9)
    assert np.allclose(c["mean_mm"], CHI3 / np.sqrt(k), rtol=0.02)
    assert np.allclose(np.array(c["ci_mm"]).mean(axis=1), c["mean_mm"], rtol=0.01)
    assert all(lo <= m <= hi for (lo, hi), m in zip(c["ci_mm"], c["mean_mm"]))
    # homogeneous subjects: narrow intervals, and every member still pays at eight
    assert c["knee"] == 8 and max(c["half_width_mm"]) < 0.02
    assert all(lo > 0 for lo, _ in c["gain_ci_mm"])
    assert np.array(c["curves_mm"]).shape == (4, 8) and np.all(np.array(c["min_mm"]) <= c["mean_mm"])
    rows = doc["single_model"]
    assert set(rows) == {"combined", "as_predicted"}
    for r in rows["as_predicted"].values():
        assert r["n"] == 1 and abs(r["mean_mm"] - CHI3) < 0.02
    first = {o[0] for o in c["orders"]}
    for name in first:
        assert np.isclose(rows["combined"][name]["mean_mm"],
                          np.mean([cv[0] for o, cv in zip(c["orders"], c["curves_mm"]) if o[0] == name]))


def test_blocks_and_rounds_follow_the_family_structure():
    tau, sigma = 1.0, 1.0
    fam = families_of(n_families=2, seeds=3)
    names = [f"m{i}" for i in range(len(fam))]
    ears, labels, G, S = synthetic(fam, tau, sigma, seed=1)
    scorer = es.SubsetScorer(weighted_mean(S, ears, reader(labels)), G, ears, names)
    doc = es.analyse(names, fam, scorer, ["blocks", "rounds"], n_orders=3, seed=0, log=lambda m: None)
    for k in range(1, 7):
        blocks = [min(k, 3), max(0, k - 3)]
        rounds = [(k + 1) // 2, k // 2]
        assert np.isclose(doc["kinds"]["blocks"]["mean_mm"][k - 1], expected(blocks, tau, sigma), rtol=0.03)
        assert np.isclose(doc["kinds"]["rounds"]["mean_mm"][k - 1], expected(rounds, tau, sigma), rtol=0.03)
    # the seeds of one family share its error: three seeds of one family lose to one seed of each of two
    assert doc["kinds"]["rounds"]["mean_mm"][1] < doc["kinds"]["blocks"]["mean_mm"][2]
    assert doc["kinds"]["blocks"]["mean_mm"][0] == doc["kinds"]["rounds"]["mean_mm"][0]   # same first source
    assert "as_predicted" not in doc["single_model"]


def test_combination_reads_labels_only_under_the_guard_and_each_subset_once(tmp_path):
    fam = families_of(n_families=2, seeds=2)
    names = [f"m{i}" for i in range(len(fam))]
    ears, labels, G, S = synthetic(fam, tau=0.5, sigma=1.0, seed=2)
    reads, calls = [], []
    inner = weighted_mean(S, ears, reader(labels, reads))

    def combine(subset):
        calls.append(subset)
        return inner(subset)

    scorer = es.SubsetScorer(combine, G, ears, names, cache_dir=tmp_path / "cache")
    doc = es.analyse(names, fam, scorer, ["blocks", "rounds", "random"], n_orders=5, seed=0, log=lambda m: None)
    assert reads and all(len(g) == 1 and folds.fold_of_ear(e) != g[0] for g, e in reads)
    assert len(calls) == len(set(calls)) == scorer.timing()["combined"]
    distinct = {tuple(sorted(o[:k])) for kind in doc["kinds"].values() for o in kind["orders"]
                for k in range(1, len(fam) + 1)} | {(n,) for n in names}
    assert len(calls) == len(distinct)
    # a second run reads every subset back from the cache, and gets the same curves
    calls.clear()
    again = es.SubsetScorer(combine, G, ears, names, cache_dir=tmp_path / "cache")
    doc2 = es.analyse(names, fam, again, ["blocks", "rounds", "random"], n_orders=5, seed=0, log=lambda m: None)
    assert not calls and again.timing()["read_back"] == len(distinct)
    assert all(doc2["kinds"][k]["mean_mm"] == doc["kinds"][k]["mean_mm"] for k in doc["kinds"])
    # a combination that reads a label of the fold it predicts is stopped by the guard
    def leaky(subset):
        with folds.guard(0):
            reader(labels)(folds.split(0)[1][0])
    with pytest.raises(folds.FoldLeak):
        es.SubsetScorer(leaky, G, ears, names)([0])
    with pytest.raises(ValueError):
        es.SubsetScorer(lambda s: np.full(G.shape, np.nan), G, ears, names)([0])
    with pytest.raises(ValueError):
        es.SubsetScorer(combine, G, ears, fam)                      # names must be distinct


def test_worker_processes_give_the_same_curves(tmp_path):
    fam = families_of(n_families=3, seeds=2)
    names = [f"m{i}" for i in range(len(fam))]
    ears, labels, G, S = synthetic(fam, tau=0.5, sigma=1.0, seed=4)
    combine = weighted_mean(S, ears, reader(labels))
    serial = es.analyse(names, fam, es.SubsetScorer(combine, G, ears, names), ["rounds", "blocks"], n_orders=3,
                        log=lambda m: None)
    scorer = es.SubsetScorer(combine, G, ears, names, cache_dir=tmp_path)
    parallel = es.analyse(names, fam, scorer, ["rounds", "blocks"], n_orders=3, workers=3, log=lambda m: None)
    assert serial["kinds"] == parallel["kinds"] and serial["single_model"] == parallel["single_model"]
    assert scorer.timing()["combined"] == len(list(tmp_path.glob("*.npz"))) > len(names)


def test_with_the_surface_combination():
    pytest.importorskip("torch")
    from pinna205.deep.ensemble import cross_validated_combination

    fam = ["a", "b", "b"]
    ears, labels, G, S = synthetic(fam, tau=0.3, sigma=1.0, seed=3)
    reads = []

    def combine(subset):
        idx = list(subset)
        out, _ = cross_validated_combination(S[idx], ears, [f"m{i}" for i in idx], [fam[i] for i in idx],
                                             reader(labels, reads), p_grid=(0.0, 8.0), poolings=("contour",))
        return out

    scorer = es.SubsetScorer(combine, G, ears, ["m0", "m1", "m2"])
    doc = es.analyse(["m0", "m1", "m2"], fam, scorer, ["rounds"], n_orders=2, seed=0, log=lambda m: None)
    m = doc["kinds"]["rounds"]["mean_mm"]
    assert m[1] < m[0] and m[2] < m[0]          # not monotone in general: with family weights 1/2, 1/2 and 1
    assert reads and all(len(g) == 1 and folds.fold_of_ear(e) != g[0] for g, e in reads)
    rows = doc["single_model"]["combined"]
    assert rows["b"]["n"] == 2 and rows["b"]["min_mm"] <= rows["b"]["mean_mm"] <= rows["b"]["max_mm"]
