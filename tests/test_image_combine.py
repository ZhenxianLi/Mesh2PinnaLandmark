import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pinna205 import folds
from pinna205.contours import Resampler
from pinna205.image import combine, ssm2d
from pinna205.schema import SCHEMA
from pinna205.shape import Rigid

GRID = {"K": (3, 5), "lam": (0.1, 1.0), "wpow": (4.0, 8.0)}


MODES = np.random.default_rng(42).normal(0.0, 1.0, (3, 3, 3))


def base_shape():
    """Every contour an arc with uneven spacing."""
    X = np.zeros((SCHEMA.n_landmarks, 3))
    for k, c in enumerate(SCHEMA.contours):
        u = np.linspace(0, 1, c.size) ** (1.0 + 0.1 * k)
        X[c.start:c.stop] = np.c_[10 * np.cos(2 * u + k), 10 * np.sin(2 * u + k), 3 * u ** 2 + k]
    return X


def ear(rng, scale=1.0):
    """A synthetic ear: the base shape deformed by three linear modes, scaled, plus a little noise."""
    X = base_shape()
    X = X + sum(c * X @ A for c, A in zip(rng.normal(0.0, 0.1, 3), MODES))
    return scale * X + 0.02 * rng.standard_normal(X.shape)


def dataset(per_fold=2, seed=0):
    """Ears of `per_fold` subjects of every fold, their labels, and three groups of decreasing quality."""
    rng = np.random.default_rng(seed)
    subjects = [s for k in range(folds.n_folds()) for s in [s for s in folds.subjects()
                                                            if folds.fold_of_subject(s) == k][:per_fold]]
    ears = [f"{s}_{side}" for s in subjects for side in ("left", "right")]
    labels = {e: ear(rng, rng.uniform(0.9, 1.1)) for e in ears}
    noise = np.array([0.3, 0.6, 1.5])[:, None, None] * np.linspace(0.5, 1.5, SCHEMA.n_landmarks)[None, :, None]
    preds = np.stack([np.stack([labels[e] + n * rng.standard_normal((SCHEMA.n_landmarks, 3)) for e in ears])
                      for n in noise])
    return ears, labels, preds


def test_weighted_geometric_median():
    rng = np.random.default_rng(0)
    good = rng.standard_normal((1, 6, 3)) + 0.01 * rng.standard_normal((4, 6, 3))
    bad = good[:1] + 50.0
    P, w = np.concatenate([good, bad]), np.ones((5, 6))
    m = combine.weighted_geometric_median(P, w)
    assert np.abs(m - good.mean(0)).max() < 0.05 < np.abs(P.mean(0) - good.mean(0)).max()
    w[-1] = 1e6                                    # a dominant weight pulls the median onto its group
    assert np.abs(combine.weighted_geometric_median(P, w) - bad[0]).max() < 1e-3
    same = np.repeat(good[:1], 3, axis=0)
    pooled = combine.weighted_geometric_median(same, np.ones((3, 6)), blocks=[(0, 3), (3, 6)])
    assert np.allclose(pooled, good[0])


def test_shape_fit_follows_the_pose_and_the_shape_model():
    rng = np.random.default_rng(1)
    shapes = np.stack([ear(rng, rng.uniform(0.9, 1.1)) for _ in range(8)])
    model = ssm2d.build_ssm(shapes, 20)
    assert model.n_components == 7                            # at most one fewer than the shapes
    T = Rigid(Rotation.from_rotvec([0.2, -0.1, 0.3]).as_matrix(), np.array([3.0, 1.0, -2.0]), 1.2)
    X = shapes[3]
    fit = ssm2d.fit_ssm(X, model, 7)
    assert np.allclose(ssm2d.fit_ssm(T.apply(X), model, 7), T.apply(fit), atol=1e-8)
    mean_in_pose = ssm2d.similarity(X, model.mean).inverse().apply(model.centre)   # zero coefficients
    err = lambda A, B: np.linalg.norm(A - B, axis=1).mean()  # noqa: E731
    assert err(fit, X) < 0.2 * err(mean_in_pose, X)           # the model explains a training shape
    assert err(ssm2d.fit_ssm(X, model, 7, lam=1e9), mean_in_pose) < 1e-6
    w = np.ones(SCHEMA.n_landmarks)
    w[:20] = 1e4                                              # heavily weighted landmarks are matched closely
    weighted, plain = ssm2d.fit_ssm(X, model, 2, weights=w), ssm2d.fit_ssm(X, model, 2)
    assert err(weighted[:20], X[:20]) < err(plain[:20], X[:20])
    ref = ssm2d.reference_shape(shapes)
    assert np.allclose(ref.mean(0), shapes.mean(axis=(0, 1)), atol=0.5)
    assert np.allclose(ssm2d.reference_shape(shapes[::-1]), ref, atol=1e-6)


def test_selection_never_reads_held_out_labels():
    ears, labels, preds = dataset()
    reads = []

    def label_of(e):
        reads.append((tuple(g.fold for g in folds._GUARDS), e))
        folds.label_access(e)                                # raises FoldLeak for a held-out ear
        return labels[e]

    groups = ("a", "b", "c")
    out, report = combine.cross_validate(groups, preds, ears, label_of, lambda e: None, "learned", GRID,
                                         log=lambda m: None)
    assert np.isfinite(out).all() and sorted(report) == list(range(folds.n_folds()))
    for guards, e in reads:
        assert len(guards) == 1 and folds.fold_of_ear(e) not in guards
    for k, r in report.items():
        assert r["labels_read"] == r["train_ears"] == len(ears) - r["test_ears"]
        assert r["chosen"]["K"] in GRID["K"] and r["chosen"]["wpow"] in GRID["wpow"]

    # changing the labels of fold 0 changes nothing that was predicted for fold 0
    shifted = {e: (x + 100.0 if folds.fold_of_ear(e) == 0 else x) for e, x in labels.items()}
    out2, _ = combine.cross_validate(groups, preds, ears, lambda e: shifted[e], lambda e: None, "learned", GRID,
                                     log=lambda m: None)
    f0 = np.array([folds.fold_of_ear(e) == 0 for e in ears])
    assert np.array_equal(out2[f0], out[f0]) and not np.allclose(out2[~f0], out[~f0])
    # on shapes the model can represent, the combination beats the best single group
    out3, _ = combine.cross_validate(groups, preds, ears, lambda e: labels[e], lambda e: None, "none", GRID,
                                     log=lambda m: None)
    L = np.stack([labels[e] for e in ears])
    assert np.linalg.norm(out3 - L, axis=-1).mean() < min(np.linalg.norm(p - L, axis=-1).mean() for p in preds)


def test_final_combiner_round_trip_and_subsets():
    ears, labels, preds = dataset(per_fold=1, seed=2)
    comb, rep = combine.fit_final(("a", "b", "c"), preds, ears, lambda e: labels[e], lambda e: None, "uniform",
                                  GRID)
    assert rep["chosen"] == {"K": comb.K, "lam": comb.lam, "wpow": comb.wpow}
    again = combine.Combiner.from_arrays(comb.to_arrays("final_"), "final_")
    P = preds[:, 0]
    assert np.allclose(again(P), comb(P)) and again.resampler.policy == "uniform"
    assert np.allclose(comb({"a": P[0], "c": P[2]}), comb.finish(combine.weighted_geometric_median(
        P[[0, 2]], comb.weights[[0, 2]])))
    with pytest.raises(ValueError):
        comb({"z": P[0]})
    assert isinstance(comb.resampler, Resampler)


def test_zero_components_skip_the_shape_fit():
    ears, labels, preds = dataset(per_fold=1, seed=3)
    L = np.stack([labels[e] for e in ears])
    comb = combine.Combiner.fit(("a", "b", "c"), preds, L, K=0, lam=0.1, wpow=4.0, resampler=Resampler())
    assert comb.K == 0 and np.allclose(comb(preds[:, 0]), comb.merge(preds[:, 0]))
    scores = combine.inner_scores(("a", "b", "c"), preds, L, [folds.fold_of_ear(e) for e in ears],
                                  [None] * len(ears), "none", {"K": (0, 3), "lam": (0.1,), "wpow": (4.0,)})
    assert set(scores) == {(0, 0.1, 4.0), (3, 0.1, 4.0)}
