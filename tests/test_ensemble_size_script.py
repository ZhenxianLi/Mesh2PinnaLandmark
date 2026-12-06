import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from pinna205 import folds
from pinna205.image import combine
from pinna205.schema import SCHEMA

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ensemble_size_script", REPO / "scripts/analysis/ensemble_size.py")
script = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = script
spec.loader.exec_module(script)

L = SCHEMA.n_landmarks
GRID = {"K": [3, 5], "lam": [0.1, 1.0], "wpow": [4.0, 8.0]}
CFG = {"grid": GRID, "ssm_weight": 2.0, "pool": "point"}


def shapes(per_fold=2, seed=0):
    """Ears of `per_fold` subjects of every fold: one arc per contour, deformed by three linear modes."""
    rng = np.random.default_rng(seed)
    base = np.zeros((L, 3))
    for k, c in enumerate(SCHEMA.contours):
        u = np.linspace(0, 1, c.size) ** (1.0 + 0.1 * k)
        base[c.start:c.stop] = np.c_[10 * np.cos(2 * u + k), 10 * np.sin(2 * u + k), 3 * u ** 2 + k]
    modes = np.random.default_rng(42).normal(size=(3, 3, 3))
    subjects = [s for k in range(folds.n_folds()) for s in [s for s in folds.subjects()
                                                            if folds.fold_of_subject(s) == k][:per_fold]]
    ears = [f"{s}_{side}" for s in subjects for side in ("left", "right")]
    labels = {e: base + sum(c * base @ A for c, A in zip(rng.normal(0, 0.1, 3), modes)) for e in ears}
    return rng, ears, labels


def guarded_reader(labels, reads):
    def label_of(ear):
        reads.append((tuple(g.fold for g in folds._GUARDS), ear))
        folds.label_access(ear)
        return labels[ear]
    return label_of


def honest(reads):
    return reads and all(len(g) == 1 and folds.fold_of_ear(e) != g[0] for g, e in reads)


def test_fast_image_combination_equals_the_nested_selection_on_the_full_ensemble():
    rng, ears, labels = shapes()
    P = np.stack([np.stack([labels[e] + s * rng.standard_normal((L, 3)) for e in ears]) for s in (0.3, 0.6, 1.2)])
    groups = ["a", "b", "c"]
    reads = []
    label_of = guarded_reader(labels, reads)
    settings = script.image_full_settings(P, groups, ears, label_of, lambda e: None, "none", CFG)
    nested = script.image_combination(P, groups, ears, label_of, lambda e: None, "none", CFG)
    fast = script.image_combination(P, groups, ears, label_of, lambda e: None, "none", CFG, settings)
    assert np.array_equal(fast((0, 1, 2)), nested((0, 1, 2)))
    assert np.isfinite(fast((1,))).all() and np.isfinite(fast((0, 2))).all()
    assert honest(reads)
    # the settings and tables of fold 0 do not depend on the labels of fold 0
    shifted = {e: x + (50.0 if folds.fold_of_ear(e) == 0 else 0.0) for e, x in labels.items()}
    f0 = np.array([folds.fold_of_ear(e) == 0 for e in ears])
    again = script.image_cross_validate_fixed(groups[:2], P[:2], ears, lambda e: shifted[e], lambda e: None, "none",
                                              settings, 2.0, "point")
    first = script.image_cross_validate_fixed(groups[:2], P[:2], ears, label_of, lambda e: None, "none", settings,
                                              2.0, "point")
    assert np.array_equal(again[f0], first[f0]) and not np.allclose(again[~f0], first[~f0])


def test_surface_combination_adds_the_prior_to_every_subset(monkeypatch):
    pytest.importorskip("torch")
    from pinna205.deep.ensemble import cross_validated_combination

    rng = np.random.default_rng(1)
    ears = folds.ears()
    G = rng.normal(scale=10.0, size=(len(ears), L, 3))
    labels = dict(zip(ears, G))
    noise = np.ones(L)
    noise[L // 2:] = 3.0
    S = np.stack([G + rng.normal(size=G.shape) * n[:, None] for n in (noise, noise[::-1], noise)]
                 + [G + rng.normal(scale=2.0, size=G.shape)])            # three members and a prior
    sources, families = ["m0", "m1", "m2", "prior"], ["a", "b", "b", "prior"]
    reads = []
    label_of = guarded_reader(labels, reads)
    combine = script.surface_combination(S, sources, families, 3, ears, label_of, lambda e: None, "none")
    direct, _ = cross_validated_combination(S[[0, 2, 3]], ears, ["m0", "m2", "prior"], ["a", "b", "prior"],
                                            label_of)
    assert np.array_equal(combine((0, 2)), direct)   # no mesh: the refinement without resampling keeps the points
    one = combine((1,))                               # a member and the prior
    assert np.isfinite(one).all() and not np.allclose(one, S[1]) and not np.allclose(one, S[3])
    assert honest(reads)
    monkeypatch.setattr(sys, "argv", ["ensemble_size.py", "--line", "surface", "--fast"])
    with pytest.raises(SystemExit):                  # --fast approximates the image line only
        script.main()
