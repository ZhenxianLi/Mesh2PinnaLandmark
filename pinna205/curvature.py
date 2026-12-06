"""Per-vertex curvature, used to break the tangential ambiguity of surface fitting.

Fitting a smooth surface to another leaves the position along the surface undetermined: a model can explain the
target surface closely while still sliding its landmarks along it. The annotated contours follow the helix,
antihelix and concha rim, which are curvature ridges, so matching on curvature as well as on position pins the
correspondence that the geometry alone leaves free.

Mean curvature comes from the cotangent Laplace-Beltrami operator: L x = 2 H n on a mesh, so H = |L x| / 2,
signed against the normal.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import trimesh


def cotangent_laplacian(mesh: trimesh.Trimesh) -> tuple[sp.csr_matrix, np.ndarray]:
    """Cotangent Laplacian and the barycentric vertex areas of a mesh."""
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    e0, e1, e2 = v[i2] - v[i1], v[i0] - v[i2], v[i1] - v[i0]
    double_area = np.maximum(np.linalg.norm(np.cross(e1, -e2), axis=1), 1e-12)
    # cot(angle at a vertex) = dot(the two edges from it) / |cross|
    cot0 = np.einsum("ij,ij->i", -e1, e2) / double_area
    cot1 = np.einsum("ij,ij->i", -e2, e0) / double_area
    cot2 = np.einsum("ij,ij->i", -e0, e1) / double_area
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    vals = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    n = len(v)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    area = np.zeros(n)
    for i in (i0, i1, i2):
        np.add.at(area, i, double_area / 6.0)
    return L.tocsr(), np.maximum(area, 1e-12)


def mean_curvature(mesh: trimesh.Trimesh, clip: float | None = 1.0) -> np.ndarray:
    """Signed mean curvature per vertex (1/mm), optionally clipped.

    Clipping keeps a few degenerate triangles from setting the scale; the feature serves for matching, where its
    shape matters more than its tails.
    """
    L, area = cotangent_laplacian(mesh)
    flow = (L @ np.asarray(mesh.vertices, float)) / (2.0 * area[:, None])
    H = np.sign(np.einsum("ij,ij->i", flow, np.asarray(mesh.vertex_normals))) * np.linalg.norm(flow, axis=1)
    if clip is not None:
        H = np.clip(H, -clip, clip)
    return np.nan_to_num(H)


def smooth_scalar(mesh: trimesh.Trimesh, values, iterations: int = 2, weight: float = 0.5) -> np.ndarray:
    """Blend a per-vertex scalar with its 1-ring mean a few times: discrete curvature is noisy at the scale of
    the triangles, and a little smoothing lets the ridges dominate."""
    edges = mesh.edges_unique
    n = len(mesh.vertices)
    A = sp.csr_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n))
    degree = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    out = np.asarray(values, float).copy()
    for _ in range(iterations):
        out = (1 - weight) * out + weight * (A @ out) / degree
    return out


def curvature_feature(mesh: trimesh.Trimesh, smooth_iterations: int = 2, clip: float = 1.0) -> np.ndarray:
    """Smoothed mean curvature, standardised to zero mean and unit variance over the mesh."""
    s = smooth_scalar(mesh, mean_curvature(mesh, clip=clip), iterations=smooth_iterations)
    scale = np.std(s)
    return np.zeros_like(s) if scale < 1e-9 else (s - s.mean()) / scale
