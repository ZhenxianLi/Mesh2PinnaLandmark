import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from pinna205 import curvature, shape


def test_procrustes_recovers_a_similarity_and_inverts():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((40, 3))
    R = Rotation.from_rotvec([0.3, -0.2, 0.9]).as_matrix()
    t = shape.Rigid(R, np.array([5.0, -2.0, 1.0]), 1.3)
    B = t.apply(A)
    s = shape.procrustes(A, B, allow_scale=True)
    assert np.allclose(s.rotation, R) and abs(s.scale - 1.3) < 1e-12 and np.allclose(s.apply(A), B)
    assert np.allclose(s.inverse().apply(B), A)
    u = shape.Rigid(Rotation.from_rotvec([0, 0.4, 0]).as_matrix(), np.array([1.0, 0, 0]), 0.8)
    assert np.allclose(u.compose(s).apply(A), u.apply(s.apply(A)))


def test_shape_model_reconstructs_its_training_shapes():
    rng = np.random.default_rng(1)
    base = rng.standard_normal((30, 3))
    shapes = np.stack([base + 0.1 * rng.standard_normal(base.shape) for _ in range(8)])
    m = shape.ShapeModel.fit(shapes, n_components=7)
    assert m.n_components == 7
    for s in shapes:
        assert np.abs(m.reconstruct(s) - s).max() < 1e-6
    assert np.all(np.abs(m.clamp(np.full(7, 1e3))) < 1e3)


def test_scaled_alignment_keeps_the_size_of_the_mean_and_converges():
    rng = np.random.default_rng(3)
    base = 10 * rng.standard_normal((30, 3))
    shapes = np.stack([base * (1 + 0.1 * rng.standard_normal()) + 0.5 * rng.standard_normal(base.shape)
                       for _ in range(8)])
    sizes = [shape.centroid_size(shape.generalized_procrustes(shapes, True, iterations=k)[1]) for k in (1, 5, 50)]
    assert np.allclose(sizes, shape.centroid_size(shapes[0]))
    m = shape.ShapeModel.fit(shapes, n_components=7, allow_scale=True)
    assert max(np.abs(m.reconstruct(s) - s).max() for s in shapes) < 1e-6


def test_curvature_of_a_sphere():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    H = curvature.mean_curvature(sphere, clip=None)
    assert abs(np.median(np.abs(H)) - 0.1) < 0.005           # 1 / radius
    capsule = trimesh.creation.capsule(height=20.0, radius=5.0, count=[32, 32])
    f = curvature.curvature_feature(capsule)
    assert abs(f.mean()) < 1e-9 and abs(f.std() - 1.0) < 1e-9
