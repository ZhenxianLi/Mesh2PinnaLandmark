import numpy as np
import pytest
import scipy.sparse as sp
import torch
import trimesh
from scipy.spatial.transform import Rotation

from pinna205.deep import data, operators

torch.set_num_threads(1)
K = 24


def blob(subdivisions: int = 3) -> trimesh.Trimesh:
    """A closed surface without symmetries, so that the low eigenvalues are simple."""
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=10.0)
    v = m.vertices * [1.0, 1.3, 1.7]
    v = v + 2.0 * np.exp(-np.sum((v - [6.0, 5.0, 8.0]) ** 2, axis=1) / 20.0)[:, None] * m.vertex_normals
    return trimesh.Trimesh(vertices=v, faces=m.faces, process=False)


@pytest.fixture(scope="module")
def mesh_ops():
    m = blob()
    return m, operators.compute_operators(m, k_eig=K)


def aligned(a, b):
    """Columns of b with their sign matched to a (eigenvectors are defined up to sign)."""
    return b * np.sign(np.sum(a * b, axis=0))


def test_eigenvectors_are_mass_orthonormal_and_sorted(mesh_ops):
    _, op = mesh_ops
    gram = op.eigenvectors.T @ (op.eigenvectors * op.mass[:, None])
    assert np.abs(gram - np.eye(K)).max() < 1e-6
    assert op.eigenvalues[0] < 1e-8 and np.all(np.diff(op.eigenvalues) >= 0)


def test_gradients_of_constant_and_of_a_coordinate(mesh_ops):
    _, op = mesh_ops
    one = np.ones(len(op.vertices))
    assert np.abs(op.grad_x @ one).max() < 1e-9 and np.abs(op.grad_y @ one).max() < 1e-9
    g = np.stack([op.grad_x @ op.vertices[:, 0], op.grad_y @ op.vertices[:, 0]], axis=1)
    assert np.abs(g - op.frames[:, :, 0]).mean() < 0.02       # d x / d tangent = x component of the tangent


def test_gradient_is_the_one_ring_least_squares_fit(mesh_ops):
    m, op = mesh_ops
    f = np.random.default_rng(0).normal(size=len(m.vertices))
    gx, gy = op.grad_x @ f, op.grad_y @ f
    for i in (0, 17, 200, 641):
        nb = np.asarray(m.vertex_neighbors[i])
        local = (m.vertices[nb] - m.vertices[i]) @ op.frames[i].T
        g = np.linalg.solve(local.T @ local + 1e-8 * np.eye(2), local.T @ (f[nb] - f[i]))
        assert np.allclose([gx[i], gy[i]], g, atol=1e-9)


def test_round_trip_through_disk(tmp_path, mesh_ops):
    _, op = mesh_ops
    op.save(tmp_path / "op.npz", extra=np.arange(3))
    back = operators.SurfaceOperators.load(tmp_path / "op.npz")
    f = np.random.default_rng(1).normal(size=len(op.vertices))
    assert np.allclose(back.eigenvalues, op.eigenvalues, rtol=1e-6)
    assert np.allclose(back.grad_y @ f, op.grad_y @ f, atol=1e-4)
    assert np.allclose(back.curvature, op.curvature, atol=1e-6)
    assert not list(tmp_path.glob("*.part"))


def test_operators_are_invariant_under_rigid_motion(mesh_ops):
    m, a = mesh_ops
    R = Rotation.from_rotvec([0.4, -0.7, 0.2]).as_matrix()
    moved = trimesh.Trimesh(vertices=m.vertices @ R.T + [30.0, -12.0, 5.0], faces=m.faces, process=False)
    b = operators.compute_operators(moved, k_eig=K)
    assert np.allclose(a.mass, b.mass, rtol=1e-9)
    assert np.allclose(a.eigenvalues, b.eigenvalues, rtol=1e-6, atol=1e-9)
    low_a, low_b = a.eigenvectors[:, :10], b.eigenvectors[:, :10]
    assert np.allclose(low_a, aligned(low_a, low_b), atol=1e-5)
    assert np.allclose(b.normals, a.normals @ R.T, atol=1e-9)
    assert np.allclose(a.curvature, b.curvature, atol=1e-6)
    f = np.random.default_rng(2).normal(size=len(m.vertices))
    norm = lambda op: np.hypot(op.grad_x @ f, op.grad_y @ f)    # independent of the tangent basis
    assert np.allclose(norm(a), norm(b), rtol=1e-6, atol=1e-9)


def test_closed_form_scaling_matches_recomputation(mesh_ops):
    m, a = mesh_ops
    s = 1.3
    c = m.vertices.mean(axis=0)
    b = operators.compute_operators(trimesh.Trimesh(vertices=(m.vertices - c) * s + c, faces=m.faces,
                                                    process=False), k_eig=K)
    ops, _, curv = data.operator_tensors(a, "cpu", K)
    scaled = {k: (v.to_dense() if v.is_sparse else v).double().numpy()
              for k, v in data.scale_ops(ops, s).items()}
    assert np.allclose(scaled["xyz"], b.vertices, atol=1e-4)
    assert np.allclose(scaled["mass"], b.mass, rtol=1e-5)
    assert np.allclose(scaled["evals"], b.eigenvalues, rtol=1e-5, atol=1e-9)
    assert np.allclose(scaled["evecs"][:, :10], aligned(scaled["evecs"][:, :10], b.eigenvectors[:, :10]),
                       atol=1e-5)
    assert np.allclose(scaled["grad_x"], b.grad_x.toarray(), atol=1e-5)
    assert np.allclose(scaled["grad_y"], b.grad_y.toarray(), atol=1e-5)
    assert np.allclose(curv.numpy()[:, 0], b.curvature, atol=1e-4)       # standardised: unchanged


def test_degenerate_vertices_get_zero_gradient_rows():
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]])
    frames = np.tile(np.array([[1.0, 0, 0], [0, 1, 0]]), (4, 1, 1))
    gx, gy = operators.gradient_operators(v, np.array([[0, 1], [0, 2], [1, 2]]), frames)
    assert isinstance(gx, sp.csr_matrix) and gx[3].nnz == 0 and np.all(np.isfinite(gx.data))


def test_eigenpairs_are_reproducible_with_a_sign_convention():
    from pinna205.curvature import cotangent_laplacian
    L, area = cotangent_laplacian(trimesh.creation.icosphere(subdivisions=3, radius=10.0))
    a = operators.laplacian_eigenpairs(L, area, 16)
    b = operators.laplacian_eigenpairs(L, area, 16)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    V = a[1]
    assert np.all(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])] > 0)
