import numpy as np
import pytest
import trimesh

from pinna205 import contours
from pinna205.schema import SCHEMA, Contour, Schema


def wavy_ear(rng, jitter=0.0):
    """A synthetic ear: every contour an arc in 3D with uneven spacing."""
    X = np.zeros((SCHEMA.n_landmarks, 3))
    for k, c in enumerate(SCHEMA.contours):
        u = np.sort(rng.uniform(0, 1, c.size))
        u = (u - u[0]) / (u[-1] - u[0])
        X[c.start:c.stop] = np.c_[10 * np.cos(2 * u + k), 10 * np.sin(2 * u + k), 3 * u ** 2 + k]
    return X + jitter * rng.standard_normal(X.shape)


def test_segments_cover_the_schema():
    segs = contours.segments()
    assert [len(s) for s in segs] == [c.size for c in SCHEMA.contours]
    toy = Schema("toy", (Contour("a", 0, 5), Contour("b", 5, 13, closed=True, anchors=(6, 9))))
    assert [s.tolist() for s in contours.segments(toy)] == [[0, 1, 2, 3, 4], [6, 7, 8, 9], [9, 10, 11, 12, 5, 6]]


def test_none_is_identity_and_uniform_spaces_evenly():
    X = wavy_ear(np.random.default_rng(0))
    assert np.array_equal(contours.Resampler.fit("none")(X), X)
    U = contours.Resampler.fit("uniform")(X)
    for s in contours.segments():
        assert np.allclose(U[s[[0, -1]]], X[s[[0, -1]]])            # the ends do not move
    # evenly spaced along the spline through the points: chords nearly equal on a smooth arc
    for s in contours.segments():
        step = np.linalg.norm(np.diff(U[s], axis=0), axis=1)
        assert step.std() / step.mean() < 0.02


def test_learned_reproduces_the_positions_of_the_training_labels():
    rng = np.random.default_rng(1)
    base = wavy_ear(rng)
    labels = np.stack([base * (1 + 0.01 * k) for k in range(5)])   # scaled copies share relative positions
    r = contours.Resampler.fit("learned", labels)
    assert np.allclose(r.fractions, np.concatenate([contours.relative_positions(base[s])
                                                    for s in contours.segments()]), atol=1e-12)
    # resampling an evenly spaced version of the curve puts the points back near their labelled positions
    U = contours.Resampler.fit("uniform")(base)
    assert np.abs(r(U) - base).max() < 0.05
    with pytest.raises(ValueError):
        contours.Resampler.fit("learned")


def test_round_trip_through_arrays():
    r = contours.Resampler.fit("learned", np.stack([wavy_ear(np.random.default_rng(k)) for k in range(3)]))
    s = contours.Resampler.from_arrays(r.to_arrays())
    assert s.policy == "learned" and np.array_equal(s.fractions, r.fractions)
    assert contours.Resampler.from_arrays(contours.Resampler().to_arrays()).policy == "none"


def test_refine_ends_on_the_surface():
    plane = trimesh.creation.box(extents=(100, 100, 1))
    X = wavy_ear(np.random.default_rng(2))
    X[:, 2] = 0.3
    out = contours.refine(X, plane, contours.Resampler.fit("uniform"))
    assert np.allclose(np.abs(out[:, 2]), 0.5, atol=1e-9)
