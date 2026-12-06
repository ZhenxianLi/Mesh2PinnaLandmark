import numpy as np
import pytest

from pinna205 import folds, metric
from pinna205.schema import SCHEMA


def straight_labels(n):
    X = np.zeros((n, SCHEMA.n_landmarks, 3))
    X[..., 0] = np.arange(SCHEMA.n_landmarks)      # every contour runs along x
    return X


def test_along_across_split():
    gts = straight_labels(2)
    preds = gts + np.array([3.0, 4.0, 0.0])
    along, across = metric.along_across(preds, gts)
    assert np.allclose(along, 3.0) and np.allclose(across, 4.0)
    assert np.allclose(metric.ear_errors(preds, gts), 5.0)
    s = metric.summarize(preds, gts, ["pp02_left", "pp02_right"])
    assert abs(s["along_share_of_squared_error"] - 9 / 25) < 1e-12


def test_bootstrap_and_paired_rule():
    ears = folds.ears()
    rng = np.random.default_rng(0)
    base = 1.0 + 0.1 * rng.standard_normal(len(ears))
    better = base - 0.05
    p = metric.paired(base, better, ears)
    assert p["subjects"] == 55 and p["folds_improved"] == 5 and p["adopt"]
    assert p["ci90_mm"][1] < 0 and abs(p["mean_diff_mm"] + 0.05) < 1e-12
    assert not metric.paired(base, base + 0.01 * rng.standard_normal(len(ears)), ears)["adopt"]
    lo, hi = metric.bootstrap(np.full(10, 2.0))
    assert lo == hi == 2.0


def test_guard_blocks_labels_of_the_held_out_fold():
    train, test = folds.split(2)
    with folds.guard(2) as g:
        folds.label_access(train[0])
        with pytest.raises(folds.FoldLeak):
            folds.label_access(test[0])
    assert g.touched == {train[0]}
    folds.label_access(test[0])             # outside the guard any label can be read


def test_guard_none_guards_nothing():
    _, test = folds.split(0)
    with folds.guard(None) as g:
        folds.label_access(test[0])
    assert g is None


def test_training_subsets_are_nested_and_keep_both_ears():
    train = folds.split(1)[0]
    subs = {f: folds.training_subset(train, f, seed=2) for f in (0.25, 0.5, 0.75, 1.0)}
    assert set(subs[0.25]) < set(subs[0.5]) < set(subs[0.75]) < set(subs[1.0]) == set(train)
    for s in subs.values():
        subj = [e.rsplit("_", 1)[0] for e in s]
        assert all(subj.count(x) == 2 for x in subj)
    assert len({e.rsplit("_", 1)[0] for e in subs[0.25]}) == 11
    assert subs[0.5] == folds.training_subset(train, 0.5, seed=2) != folds.training_subset(train, 0.5, seed=3)
