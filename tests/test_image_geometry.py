import numpy as np
import trimesh
from scipy.ndimage import binary_erosion

from pinna205.crop import roi
from pinna205.image import render
from pinna205.image.frame import Frame


def plane(a=0.0, b=0.0, y0=80.0, step=2.0):
    """The plane y = y0 + a (x + 5) + b (z - 2.5) over a grid wider than the crop box."""
    x, z = np.meshgrid(np.arange(-70.0, 60.0 + step, step), np.arange(-70.0, 75.0 + step, step))
    V = np.c_[x.ravel(), (y0 + a * (x + 5) + b * (z - 2.5)).ravel(), z.ravel()]
    nx = x.shape[1]
    i = (np.arange(x.shape[0] - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel()
    F = np.r_[np.c_[i, i + nx, i + 1], np.c_[i + 1, i + nx, i + nx + 1]]
    return trimesh.Trimesh(V, F, process=False)


def test_frame_round_trip_and_pixel_centres():
    f = Frame(x0=-50.0, z1=52.5, px=0.5, H=200, W=180)
    rng = np.random.default_rng(0)
    xyz = rng.uniform([-50, 0, -47.5], [40, 100, 52.5], (50, 3))
    uv = f.to_uv(xyz)
    x, z = f.to_xz(uv)
    assert np.allclose(x, xyz[:, 0]) and np.allclose(z, xyz[:, 2])
    assert np.allclose(f.to_uv(np.c_[x, xyz[:, 1], z]), uv)
    assert Frame.from_array(f.as_array()) == f
    img = rng.standard_normal((f.H, f.W))
    centres = np.c_[np.arange(5) + 0.5, 2 * np.arange(5) + 0.5]
    assert np.allclose(f.sample(img, centres), img[2 * np.arange(5), np.arange(5)])
    assert np.isclose(f.sample(img, [[1.0, 0.5]])[0], 0.5 * (img[0, 0] + img[0, 1]))


def test_view_frame_holds_the_rotated_crop_box():
    lower, upper = roi()
    corners = np.array([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
                        for z in (lower[2], upper[2])])
    for v in render.parse_views("0,0;0,20;25,20;40,35;-25,45"):
        f, c = render.view_frame(v, 0.5)
        assert np.allclose(c, 0.5 * (lower + upper))
        uv, _ = render.project(corners, f, v.R(), c)
        assert uv.min() >= -1e-9 and np.all(uv.max(0) <= np.array([f.W, f.H]) + 1e-9)
        assert np.allclose(render.from_view(render.to_view(corners, v.R(), c), v.R(), c), corners)


def test_render_of_a_plane_gives_its_depth():
    v = render.View(0, 0)
    f, c = render.view_frame(v, 1.0)
    d, n, m = render.render(plane(y0=80.0), f, v.R(), c)
    assert m.all() and np.allclose(d, 80.0, atol=1e-4) and np.allclose(n, [0, 1, 0], atol=1e-6)

    a, b = 0.2, -0.1          # the outermost sample of a pixel lies up to a corner away from its centre
    d, n, m = render.render(plane(a, b), f, v.R(), c)
    u, w = np.meshgrid(np.arange(f.W) + 0.5, np.arange(f.H) + 0.5)
    x, z = f.to_xz(np.stack([u, w], -1))
    bound = (abs(a) + abs(b)) * f.px / 2
    assert m.all() and np.abs(d - (80.0 + a * (x + 5) + b * (z - 2.5))).max() <= bound + 1e-4


def test_lift_lands_on_the_rendered_surface():
    rng = np.random.default_rng(1)
    for v in (render.View(0, 0), render.View(25, 20)):
        f, c = render.view_frame(v, 1.0)
        d, _, m = render.render(plane(y0=80.0), f, v.R(), c)
        nv = v.R() @ np.array([0.0, 1.0, 0.0])          # normal of the plane in the frame of the view
        bound = (abs(nv[0]) + abs(nv[2])) * f.px / 2    # depth slopes times half a pixel, back along the normal
        inner = np.argwhere(binary_erosion(m, iterations=2))
        pick = inner[rng.choice(len(inner), 200, replace=False)]
        uv = pick[:, ::-1] + rng.uniform(0.0, 1.0, (200, 2))
        p = render.lift(uv, d, f, v.R(), c)
        assert np.abs(p[:, 1] - 80.0).max() <= bound + 1e-4
        q, depth = render.project(p, f, v.R(), c)
        assert np.allclose(q, uv) and np.allclose(depth, f.sample(d, uv))
        assert np.allclose(render.lift(uv, d, f, v.R(), c, offset=np.full(200, 2.0)) - p,
                           2.0 * (v.R().T @ np.array([0.0, 1.0, 0.0])))


def test_posed_moves_the_mesh():
    from scipy.spatial.transform import Rotation

    from pinna205.shape import Rigid
    T = Rigid(Rotation.from_rotvec([0.05, -0.1, 0.08]).as_matrix(), np.array([1.0, -2.0, 0.5]), 1.05)
    mesh = plane(0.1, 0.05)
    moved = render.posed(mesh, T)
    assert np.allclose(moved.vertices, T.apply(mesh.vertices)) and render.posed(mesh, None) is mesh


def test_targets_and_prediction_lift_back_to_the_labels_through_a_pose():
    from scipy.spatial.transform import Rotation

    from pinna205.image.net import DEPTH_SCALE
    from pinna205.image.train import TrainConfig, Trainer, targets
    from pinna205.shape import Rigid
    rng = np.random.default_rng(3)
    T = Rigid(Rotation.from_rotvec([0.05, -0.1, 0.08]).as_matrix(), np.array([1.0, -2.0, 0.5]), 1.05)
    a, b = 0.1, -0.05
    x, z = rng.uniform(-30, 20, 40), rng.uniform(-30, 30, 40)
    labels = np.c_[x, 80.0 + a * (x + 5) + b * (z - 2.5) + rng.uniform(-3, 3, 40), z]   # off the surface too
    v = render.View(25, 20)
    f, c = render.view_frame(v, 1.0)
    d, n, m = render.render(render.posed(plane(a, b), T), f, v.R(), c)
    UV, VIS, DOFF = targets(labels[None], d[None], f, v.R(), c, [T], occl_mm=1.0)
    p = render.lift(UV[0], d, f, v.R(), c, DOFF[0] * DEPTH_SCALE)
    assert np.allclose(T.inverse().apply(p), labels, atol=1e-6)
    assert np.array_equal(VIS[0], DOFF[0] * DEPTH_SCALE > -1.0)            # hidden: more than 1 mm behind
    perfect = Trainer.__new__(Trainer)
    perfect.cfg = TrainConfig()
    perfect.predict = lambda x, tta=None: (UV[0], np.ones(len(labels)), DOFF[0] * DEPTH_SCALE)
    out, conf = Trainer.predict_points(perfect, d, n, m, f, v.R(), c, T)
    assert np.allclose(out, labels, atol=1e-6)
