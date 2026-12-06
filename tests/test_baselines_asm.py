import numpy as np
import pytest
import trimesh
from scipy.ndimage import gaussian_filter

from pinna205 import contours, fantini, folds
from pinna205.baselines import asm
from pinna205.schema import SCHEMA

ANGLES = 0.3 + 0.95 * 2 * np.pi * np.arange(SCHEMA.n_landmarks) / SCHEMA.n_landmarks   # four arcs, one ellipse


def ellipse(centre, axes, turn=0.0, t=ANGLES):
    """Points (column, row) on an ellipse."""
    p = np.c_[axes[0] * np.cos(t), axes[1] * np.sin(t)]
    c, s = np.cos(turn), np.sin(turn)
    return p @ np.array([[c, s], [-s, c]]) + centre


def ellipse_image(centre, axes, turn=0.0):
    """Depth image (mm) of a raised elliptic plateau with a blurred rim."""
    col, row = np.meshgrid(np.arange(1, fantini.IMG_W + 1), np.arange(1, fantini.IMG_H + 1))
    c, s = np.cos(turn), np.sin(turn)
    u = (col - centre[0]) * c + (row - centre[1]) * s
    v = (row - centre[1]) * c - (col - centre[0]) * s
    inside = (u / axes[0]) ** 2 + (v / axes[1]) ** 2 < 1
    return gaussian_filter(50.0 + 10.0 * inside, 1.5)


def ellipse_set(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        centre = np.array([70.0, 80.0]) + rng.uniform(-3, 3, 2)
        axes = np.array([30.0, 42.0]) + rng.uniform(-3, 3, 2)
        turn = rng.uniform(-0.1, 0.1)
        out.append((ellipse_image(centre, axes, turn), ellipse(centre, axes, turn)))
    return [i for i, _ in out], np.stack([s for _, s in out])


def plane(y, n=90):
    """Square mesh (mm) parallel to the x-z plane that covers the window of the images."""
    xs, zs = np.meshgrid(np.linspace(-50, 40, n), np.linspace(-45, 50, n))
    V = np.c_[xs.ravel(), np.full(xs.size, y), zs.ravel()]
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return trimesh.Trimesh(V, np.r_[np.c_[a, b, d], np.c_[a, d, c]], process=False)


def test_shape_model_reconstructs_its_training_shapes():
    rng = np.random.default_rng(0)
    base = ellipse(np.zeros(2), (30.0, 42.0))
    shapes = []
    for _ in range(12):
        x = base + 1.5 * np.sin(np.outer(ANGLES, rng.uniform(1, 4, 2)) + rng.uniform(0, 6, 2)) \
            + 0.2 * rng.standard_normal(base.shape)
        a, t = rng.uniform(0.8, 1.2) * np.exp(1j * rng.uniform(-0.4, 0.4)), complex(*rng.uniform(40, 90, 2))
        shapes.append(asm.transform(x, a, t))
    shapes = np.stack(shapes)
    pdm = asm.ShapeModel2D.fit(shapes, var_fraction=1.0)
    assert pdm.n_modes == len(shapes) - 1
    assert np.allclose(pdm.modes @ pdm.modes.T, np.eye(pdm.n_modes), atol=1e-9)
    for X in shapes:
        Y, _ = pdm.fit_points(X, n_sigma=None)
        assert np.abs(Y - X).max() < 1e-6
    few = asm.ShapeModel2D.fit(shapes, var_fraction=0.9)
    assert few.n_modes < pdm.n_modes
    _, b = few.fit_points(shapes[0] + 30 * rng.standard_normal(base.shape))
    assert np.all(np.abs(b) <= 3 * np.sqrt(few.variance) + 1e-9)
    a, t = asm.similarity(shapes[0], shapes[1])                    # a similarity, never a reflection
    assert abs(a) > 0 and np.allclose(asm.inverse(asm.transform(shapes[0], a, t), a, t), shapes[0])


def test_profile_search_recovers_a_shifted_contour():
    images, shapes = ellipse_set(10, seed=1)
    pyramids = [asm.pyramid(i, 3) for i in images]
    test_image = ellipse_image((71.0, 79.0), (31.0, 41.0), 0.05)
    truth = ellipse((71.0, 79.0), (31.0, 41.0), 0.05)
    shifted = truth + 3.0 * asm.normals(truth)
    pm = asm.ProfileModel.fit(pyramids, shapes, half=4, levels=1)
    found, step = pm.suggest(asm.pyramid(test_image, 1)[0], shifted, level=0, search_half=5)
    assert asm.pixel_error(shifted, truth) > 2.9
    assert asm.pixel_error(found, truth) < 0.5
    assert np.mean(step == -3) > 0.8
    # the full search from a moved, turned and scaled start ends on the edge; on an ellipse the points may slide
    # along it, so the distance to the curve is the measure
    model = asm.ASM.train(pyramids, shapes, asm.Config(profile_half=4, search_half=3, var_fraction=0.99))
    curve = ellipse((71.0, 79.0), (31.0, 41.0), 0.05, np.linspace(0, 2 * np.pi, 20000))
    start = asm.transform(truth, 1.08 * np.exp(0.04j), complex(2.0, -3.0))
    found = model.search(test_image, start)
    assert np.linalg.norm(start[:, None] - curve[None], axis=-1).min(1).mean() > 4.0
    assert np.linalg.norm(found[:, None] - curve[None], axis=-1).min(1).mean() < 0.5
    assert asm.pixel_error(found, truth) < 0.25 * asm.pixel_error(start, truth)


def test_lifting_lands_on_the_surface():
    flat = plane(70.0)
    img = asm.render(flat.vertices)
    assert img.shape == (fantini.IMG_H, fantini.IMG_W) and np.allclose(img, 70.0)
    rng = np.random.default_rng(0)
    pix = np.c_[rng.uniform(5, fantini.IMG_W - 5, 50), rng.uniform(5, fantini.IMG_H - 5, 50)]
    P = asm.lift(pix, img, flat)
    x, z = fantini.pixel_to_xz(pix[:, 0], pix[:, 1])
    assert np.allclose(P, np.c_[1000 * x, np.full(50, 70.0), 1000 * z], atol=1e-9)
    right = plane(-70.0)
    assert np.allclose(asm.lift(pix, asm.render(right.vertices, "right"), right, "right")[:, 1], -70.0)

    ball = trimesh.creation.icosphere(subdivisions=5, radius=25.0)
    ball.apply_translation([-5.0, 45.0, 3.0])
    img = asm.render(ball.vertices)
    col, row = fantini.xz_to_pixel(np.array([-0.005, 0.005, -0.015, 0.0]),
                                   np.array([0.003, 0.010, -0.005, -0.012]))
    P = asm.lift(np.c_[col, row], img, ball)
    _, distance, _ = trimesh.proximity.closest_point(ball, P)
    assert np.abs(distance).max() < 1e-6
    assert np.abs(np.linalg.norm(P - [-5.0, 45.0, 3.0], axis=1) - 25.0).max() < 0.05
    want_x, want_z = fantini.pixel_to_xz(col, row)
    assert np.abs(P[:, 0] - 1000 * want_x).max() < 0.5 and np.abs(P[:, 2] - 1000 * want_z).max() < 0.5


def test_training_respects_the_fold_guard():
    train, test = folds.split(3)
    with pytest.raises(folds.FoldLeak):
        asm.train_fold(3, [test[0]], images={})
    with pytest.raises(folds.FoldLeak):
        asm.train_fold(3, train[:3] + test[:1], images={})

    by_group = {}
    for e in train:
        by_group.setdefault(folds.fold_of_ear(e), []).append(e)
    ears = [e for g in sorted(by_group)[:3] for e in by_group[g][:3]]
    images, shapes = ellipse_set(len(ears), seed=2)
    table = dict(zip(ears, shapes))

    def read(names):
        for e in names:
            folds.label_access(e)
        return np.stack([table[e] for e in names])

    with folds.guard(3) as g:
        model, rows, fits = asm.train_fold(3, ears, dict(zip(ears, images)), read=read,
                                           grid={"profile_half": (3, 4), "search_half": (2,),
                                                 "var_fraction": (0.95,), "iterations": (3,)})
    assert g.touched == set(ears)
    assert len(rows) == 2 and model.config.profile_half in (3, 4)
    start_error = np.mean([asm.pixel_error(shapes.mean(axis=0), s) for s in shapes])
    assert fits.shape == shapes.shape
    assert abs(asm.pixel_error(fits, shapes) - min(r["pixel_error"] for r in rows)) < 1e-4
    assert asm.pixel_error(fits, shapes) < 0.7 * start_error
    assert model.search(images[0]).shape == (SCHEMA.n_landmarks, 2)


def test_resampling_is_chosen_on_the_training_fits():
    flat = plane(70.0)
    img = asm.render(flat.vertices)
    _, shapes = ellipse_set(6, seed=3)
    labels = np.stack([asm.lift(s, img, flat) for s in shapes])
    fits = np.stack([contours.resample(s, contours.uniform_fractions()) for s in shapes])   # spacing lost
    policy, errors = asm.choose_resampling(fits, [img] * 6, [flat] * 6, labels, [0, 0, 0, 1, 1, 1])
    assert set(errors) == set(contours.POLICIES)
    assert policy == "learned" and errors["learned"] < 0.5 * errors["none"]
