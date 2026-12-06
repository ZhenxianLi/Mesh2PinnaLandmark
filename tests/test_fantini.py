import numpy as np
import trimesh

from pinna205 import fantini as F


def plane(y, x=(-0.06, 0.05), z=(-0.06, 0.06), n=60):
    xs, zs = np.meshgrid(np.linspace(*x, n), np.linspace(*z, n))
    V = np.c_[xs.ravel(), np.full(xs.size, y), zs.ravel()]
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return trimesh.Trimesh(V, np.r_[np.c_[a, b, d], np.c_[a, d, c]], process=False)


def test_grid_corners_and_spacing():
    assert np.allclose(F.pixel_to_xz(1, 1), (0.03, -0.0375))
    assert np.allclose(F.pixel_to_xz(F.IMG_W, F.IMG_H), (-0.04, 0.0425))
    assert np.isclose(F.DU, 0.07 / 139) and np.isclose(F.DV, 0.08 / 159)


def test_ear_pit_is_near_the_origin():
    x, z = F.pixel_to_xz(60, 75)
    assert abs(x) < F.DU and abs(z) < F.DV


def test_round_trip():
    rng = np.random.default_rng(0)
    c, r = rng.uniform(1, F.IMG_W, 50), rng.uniform(1, F.IMG_H, 50)
    c2, r2 = F.xz_to_pixel(*F.pixel_to_xz(c, r))
    assert np.allclose(c, c2) and np.allclose(r, r2)


def test_render_plane_both_sides():
    for side, y in (("left", 0.07), ("right", -0.07)):
        img = F.render_depth(plane(y).vertices, side)
        inner = img[5:-5, 5:-5]
        assert np.isfinite(inner).all() and np.allclose(inner, 0.07)


def test_cast_returns_the_outer_surface():
    for side, near, far in (("left", 0.08, 0.06), ("right", -0.08, -0.06)):
        mesh = trimesh.util.concatenate([plane(near), plane(far)])
        P = F.cast(mesh, [0.0, 0.01], [0.0, -0.01], side)
        assert np.allclose(P[:, 1], near)


def test_neighbourhood_search_reaches_the_reference_depth():
    # outer surface at y = 0.08 for x > 0, at y = 0.05 behind it for x < 0
    mesh = trimesh.util.concatenate([plane(0.08, x=(0.0, 0.05)), plane(0.05)])
    col, row = F.xz_to_pixel(-0.0002, 0.0)        # just off the edge, on the far surface
    assert np.isclose(F.lift(mesh, col, row, "left")[0, 1], 0.05)
    P, offset, status = F.search_neighbourhood(mesh, float(col), float(row), "left", ref_depth=0.08)
    assert status == "near" and np.isclose(P[1], 0.08) and np.hypot(*offset) <= 1.0
