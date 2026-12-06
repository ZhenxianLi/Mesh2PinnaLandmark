"""Optimal-step non-rigid ICP (Amberg et al., CVPR 2007), which puts the template ear into correspondence with
every training ear.

Every template vertex i carries its own affine transform X_i (4 x 3, acting on the row [v_i, 1]). The energy

    E(X) = sum_i w_i |[v_i, 1] X_i - u_i|^2       data: each vertex towards its closest target point u_i
         + alpha^2 sum_(i,j) |G (X_i - X_j)|^2    stiffness: the transforms of neighbouring vertices stay alike
         + beta^2 sum_l |q_l(X) - p_l|^2          landmarks: template landmark q_l onto the label p_l

is quadratic in X (a template landmark is a fixed mix of three vertices), so every iteration is one sparse
linear solve. Alpha is lowered from stiff to flexible: the template first moves as a whole and then follows
the detail. The landmark term is used only on labelled training ears. It fixes the correspondence along the
surface, which the surface distance leaves free: a smooth surface can be matched in many ways that fit equally
well but place the landmarks differently along a ridge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .shape import IDENTITY, Rigid, procrustes


@dataclass(frozen=True)
class NICPConfig:
    """Annealing schedule, landmark weight and the rejection of unreliable correspondences."""
    alphas: tuple[float, ...] = (200.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5)   # stiffness, stiff to flexible
    inner_iterations: int = 3
    gamma: float = 1.0               # weight of the translation part in the stiffness term
    max_distance: float = 12.0       # mm; farther correspondences are dropped
    normal_threshold: float = 0.5    # cosine; correspondences whose normals disagree more are dropped
    landmark_weight: float = 0.0     # beta; positive only when registering a labelled ear
    tolerance: float = 1e-3          # mm; mean vertex movement that ends a stiffness level early


def stiffness_matrix(n_vertices: int, edges, gamma: float = 1.0) -> sp.csr_matrix:
    """kron(M, G) with M the edge-vertex incidence matrix and G = diag(1, 1, 1, gamma): the difference of the
    transforms at the two ends of every edge."""
    edges = np.asarray(edges, np.int64)
    e = np.arange(len(edges))
    signs = np.r_[np.ones(len(e)), -np.ones(len(e))]
    M = sp.csr_matrix((signs, (np.r_[e, e], np.r_[edges[:, 0], edges[:, 1]])), shape=(len(edges), n_vertices))
    return sp.kron(M, sp.diags([1.0, 1.0, 1.0, gamma]), format="csr")


def data_matrix(vertices) -> sp.csr_matrix:
    """Block-diagonal (n, 4 n) map from the stacked transforms X to the transformed vertices."""
    v = np.asarray(vertices, float)
    n = len(v)
    rows = np.repeat(np.arange(n), 4)
    cols = (np.arange(n)[:, None] * 4 + np.arange(4)[None, :]).ravel()
    return sp.csr_matrix((np.c_[v, np.ones(n)].ravel(), (rows, cols)), shape=(n, 4 * n))


def landmark_operator(n_vertices: int, faces, face_idx, bary) -> sp.csr_matrix:
    """Sparse (n_landmarks, n_vertices) map from vertices to landmarks.

    A landmark is a fixed barycentric mix of the three vertices of one face, so the landmark term stays linear
    in the unknowns.
    """
    tri = np.asarray(faces)[np.asarray(face_idx)]
    rows = np.repeat(np.arange(len(tri)), 3)
    return sp.csr_matrix((np.asarray(bary, float).ravel(), (rows, tri.ravel())), shape=(len(tri), n_vertices))


def rigid_icp(points, target: trimesh.Trimesh, initial: Rigid | None = None, iterations: int = 12) -> Rigid:
    """Rigid transform of `points` onto the vertices of `target` by point-to-point ICP, starting at `initial`.

    The heads share one frame (origin between the ear canals), so the start is already close and ICP only
    removes the residual difference of pose between two ears.
    """
    tree = cKDTree(target.vertices)
    target_vertices = np.asarray(target.vertices)
    transform = initial or IDENTITY
    current = transform.apply(points)
    for _ in range(iterations):
        _, idx = tree.query(current)
        step = procrustes(current, target_vertices[idx])
        current = step.apply(current)
        transform = step.compose(transform)
    return transform


def register(template: trimesh.Trimesh, target: trimesh.Trimesh, config: NICPConfig | None = None,
             target_landmarks=None, landmark_map: sp.csr_matrix | None = None,
             initial: Rigid | None = None) -> np.ndarray:
    """Deform `template` onto `target`; returns the deformed vertices (n_vertices, 3).

    `initial` places the template before the deformation. `landmark_map` (`landmark_operator`) reads the
    template landmarks off its vertices; together with `target_landmarks` and a positive `landmark_weight` it
    switches the landmark term on.
    """
    cfg = config or NICPConfig()
    initial = initial or IDENTITY
    source = initial.apply(template.vertices)
    normals = np.asarray(template.vertex_normals) @ initial.rotation.T
    n = len(source)
    D = data_matrix(source)
    S = stiffness_matrix(n, template.edges_unique, cfg.gamma)
    StS = (S.T @ S).tocsc()
    ridge = sp.identity(4 * n, format="csc") * 1e-6     # keeps vertices without any data term determined
    tree = cKDTree(target.vertices)
    target_vertices = np.asarray(target.vertices)
    target_normals = np.asarray(target.vertex_normals)

    use_landmarks = cfg.landmark_weight > 0 and target_landmarks is not None and landmark_map is not None
    if use_landmarks:
        L = (landmark_map @ D).tocsr()
        LtL = cfg.landmark_weight ** 2 * (L.T @ L)
        LtP = cfg.landmark_weight ** 2 * (L.T @ np.asarray(target_landmarks, float))

    X = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    deformed = source.copy()
    for alpha in cfg.alphas:
        for _ in range(cfg.inner_iterations):
            distance, idx = tree.query(deformed)
            w = (distance < cfg.max_distance).astype(float)
            if cfg.normal_threshold > 0:
                turned = np.einsum("ij,ijk->ik", normals, X.reshape(n, 4, 3)[:, :3, :])
                turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-9)
                w *= np.einsum("ij,ij->i", turned, target_normals[idx]) > cfg.normal_threshold
            DtW = D.T @ sp.diags(w)
            lhs = alpha ** 2 * StS + DtW @ D + ridge
            rhs = DtW @ target_vertices[idx]
            if use_landmarks:
                lhs = lhs + LtL
                rhs = rhs + LtP
            X = splu(sp.csc_matrix(lhs)).solve(np.asarray(rhs))
            previous, deformed = deformed, np.asarray(D @ X)
            if np.linalg.norm(deformed - previous, axis=1).mean() < cfg.tolerance:
                break
    return deformed
