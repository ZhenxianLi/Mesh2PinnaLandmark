import numpy as np
import pytest

from pinna205.schema import SCHEMA, Contour, Schema


def test_layout():
    assert SCHEMA.n_landmarks == 205
    assert [c.size for c in SCHEMA.contours] == [49, 68, 18, 70]
    assert SCHEMA.anchors.tolist() == [0, 48, 49, 116, 117, 134, 135, 204]
    assert SCHEMA.blocks == SCHEMA.ranges()
    assert np.bincount(SCHEMA.contour_ids()).tolist() == [49, 68, 18, 70]


def test_published_matlab_ranges():
    # the published indices are 1-based and inclusive: 1-49, 50-117, 118-135, 136-205
    assert [(c.start + 1, c.stop) for c in SCHEMA.contours] == [(1, 49), (50, 117), (118, 135), (136, 205)]


def test_dict_round_trip():
    assert Schema.from_dict(SCHEMA.to_dict()) == SCHEMA


def test_tangents_on_straight_contours():
    X = np.zeros((SCHEMA.n_landmarks, 3))
    X[:, 0] = np.arange(SCHEMA.n_landmarks)
    assert np.allclose(SCHEMA.tangents(X), [1.0, 0.0, 0.0])


def test_closed_contour_and_inner_anchors():
    toy = Schema("toy", (Contour("a", 0, 5), Contour("b", 5, 13, closed=True, anchors=(6, 9)),
                         Contour("c", 13, 17, anchors=(13, 14, 16))))
    assert toy.n_landmarks == 17
    assert toy.contour("b").segments() == [(6, 9), (9, 6)]
    assert toy.contour("c").segments() == [(13, 14), (14, 16)]
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    X = np.zeros((17, 3))
    X[5:13, :2] = np.c_[np.cos(t), np.sin(t)]
    T = toy.tangents(X)[5:13]
    assert np.allclose(np.sum(T[:, :2] * X[5:13, :2], axis=1), 0.0, atol=1e-12)


def test_invalid_layouts():
    with pytest.raises(ValueError):
        Schema("gap", (Contour("a", 0, 5), Contour("b", 6, 9)))
    with pytest.raises(ValueError):
        Contour("a", 0, 5, anchors=(1, 4))
    with pytest.raises(ValueError):
        Schema("blocks", (Contour("a", 0, 5),), blocks=((0, 3),))


def test_mirror():
    D = SCHEMA.mirror()
    assert np.allclose(D @ D, np.eye(3)) and D[1, 1] == -1.0


def test_named_points():
    assert SCHEMA.point("tragus") == 68 and SCHEMA.contour_ids()[68] == 1
    assert Schema.from_dict(SCHEMA.to_dict()).named == SCHEMA.named
    with pytest.raises(KeyError):
        SCHEMA.point("lobule")
    with pytest.raises(ValueError):
        Schema("bad", (Contour("a", 0, 5),), named=(("x", 5),))
