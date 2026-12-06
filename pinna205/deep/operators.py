"""Spectral and gradient operators of a surface mesh, computed once per mesh and cached.

DiffusionNet (Sharp et al., ACM TOG 2022) propagates features by heat diffusion on the surface. Diffusion for a
time t is exp(-t L), applied in the eigenbasis of the generalised problem L phi = lambda M phi as
Phi diag(exp(-t lambda)) Phi^T M. It depends on the Laplacian and the vertex areas, not on the vertex indices or
the triangle layout, so one network serves crops of very different resolution. Per mesh we keep the first k
eigenpairs, the lumped masses, the tangent-plane gradient operators read by the spatial-gradient features, the
vertex normals and the curvature feature.

The eigensolve dominates the cost of a forward pass on a new mesh, which is why the operators are cached
(`scripts/surface/build_operators.py`) and shared by every member of the ensemble.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh

from .. import curvature

FIELDS = ("vertices", "faces", "mass", "eigenvalues", "eigenvectors", "normals", "frames", "curvature")


@dataclass
class SurfaceOperators:
    """Everything the network needs to know about one mesh; float32 on disk."""
    vertices: np.ndarray          # (V, 3) mm
    faces: np.ndarray             # (F, 3)
    mass: np.ndarray              # (V,) lumped vertex areas, mm^2
    eigenvalues: np.ndarray       # (k,) ascending, 1/mm^2
    eigenvectors: np.ndarray      # (V, k) mass-orthonormal
    grad_x: sp.csr_matrix         # (V, V) gradient component along the first tangent of each vertex
    grad_y: sp.csr_matrix         # (V, V) gradient component along the second tangent
    normals: np.ndarray           # (V, 3) unit vertex normals
    frames: np.ndarray            # (V, 2, 3) tangent basis of each vertex
    curvature: np.ndarray = field(default_factory=lambda: np.zeros(0))   # (V,) standardised mean curvature

    @property
    def k(self) -> int:
        return len(self.eigenvalues)

    def arrays(self) -> dict:
        out = {}
        for name in FIELDS:
            a = np.asarray(getattr(self, name))
            out[name] = a.astype(np.int32) if name == "faces" else a.astype(np.float32)
        for tag, m in (("gx", self.grad_x.tocsr()), ("gy", self.grad_y.tocsr())):
            out[f"{tag}_data"] = m.data.astype(np.float32)
            out[f"{tag}_indices"] = m.indices.astype(np.int32)
            out[f"{tag}_indptr"] = m.indptr.astype(np.int64)
        return out

    def save(self, path, **extra) -> None:
        """Write the operators, and any extra arrays, to an npz; atomically, so that an interrupted run never
        leaves a truncated file behind."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **self.arrays(), **extra)
        os.replace(tmp, path)

    @classmethod
    def from_arrays(cls, d) -> "SurfaceOperators":
        n = len(d["vertices"])

        def csr(tag):
            return sp.csr_matrix((d[f"{tag}_data"], d[f"{tag}_indices"], d[f"{tag}_indptr"]), shape=(n, n))

        return cls(vertices=d["vertices"], faces=d["faces"], mass=d["mass"], eigenvalues=d["eigenvalues"],
                   eigenvectors=d["eigenvectors"], grad_x=csr("gx"), grad_y=csr("gy"), normals=d["normals"],
                   frames=d["frames"], curvature=d["curvature"])

    @classmethod
    def load(cls, path) -> "SurfaceOperators":
        with np.load(path) as d:
            return cls.from_arrays({k: d[k] for k in d.files})


def tangent_frames(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Unit vertex normals and an orthonormal tangent basis per vertex (any basis: the gradient features are
    invariant to a rotation of the basis within the tangent plane)."""
    normals = np.array(mesh.vertex_normals, dtype=np.float64, copy=True)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    helper = np.tile([1.0, 0.0, 0.0], (len(normals), 1))
    helper[np.abs(normals[:, 0]) > 0.9] = [0.0, 1.0, 0.0]
    t1 = helper - (helper * normals).sum(1, keepdims=True) * normals
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(normals, t1)
    return normals, np.stack([t1, t2], axis=1)


def gradient_operators(vertices, edges, frames) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Least-squares tangent gradient at every vertex from its 1-ring, as two sparse (V, V) matrices.

    At vertex i with neighbours j the 2-vector g that minimises sum_j (g . e_ij - (f_j - f_i))^2, with e_ij the
    edge expressed in the tangent frame of i, is linear in f, so the gradient is a sparse matrix. A vertex with
    fewer than two neighbours gets a zero row.
    """
    v = np.asarray(vertices, float)
    n = len(v)
    i = np.concatenate([edges[:, 0], edges[:, 1]]).astype(np.int64)
    j = np.concatenate([edges[:, 1], edges[:, 0]]).astype(np.int64)
    local = np.einsum("mkd,md->mk", frames[i], v[j] - v[i])   # the normal component drops out
    a = np.bincount(i, local[:, 0] ** 2, n) + 1e-8
    b = np.bincount(i, local[:, 0] * local[:, 1], n)
    c = np.bincount(i, local[:, 1] ** 2, n) + 1e-8
    det = a * c - b * b
    ok = np.bincount(i, minlength=n) >= 2
    det[~ok] = 1.0
    cx = (c[i] * local[:, 0] - b[i] * local[:, 1]) / det[i]
    cy = (a[i] * local[:, 1] - b[i] * local[:, 0]) / det[i]
    keep = ok[i]
    rows = np.concatenate([i[keep], np.arange(n)])
    cols = np.concatenate([j[keep], np.arange(n)])
    out = []
    for coef in (cx, cy):
        diag = -np.bincount(i[keep], coef[keep], n)
        m = sp.csr_matrix((np.concatenate([coef[keep], diag]), (rows, cols)), shape=(n, n))
        m.eliminate_zeros()
        out.append(m)
    return out[0], out[1]


def laplacian_eigenpairs(L: sp.spmatrix, mass: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k smallest eigenpairs of L phi = lambda M phi, by shift-invert just below zero.

    The solver starts from a fixed vector and every eigenvector is signed so that its largest entry is
    positive: the diffusion does not depend on the signs, but the files of one mesh are then the same on every
    run. The start vector is pseudo-random, as the constant vector spans an invariant subspace of L.
    """
    M = sp.diags(mass).tocsc()
    v0 = np.random.default_rng(0).standard_normal(L.shape[0])
    try:
        vals, vecs = spla.eigsh(L.tocsc(), k=k, M=M, sigma=-1e-8, which="LM", tol=1e-6, v0=v0)
    except RuntimeError:    # a factorisation that fails, or no convergence: shift the spectrum slightly
        vals, vecs = spla.eigsh((L + 1e-6 * M).tocsc(), k=k, M=M, sigma=-1e-8, which="LM", v0=v0)
    order = np.argsort(vals)
    vecs = vecs[:, order]
    vecs *= np.sign(vecs[np.abs(vecs).argmax(axis=0), np.arange(vecs.shape[1])])
    return np.maximum(vals[order], 0.0), vecs


def compute_operators(mesh: trimesh.Trimesh, k_eig: int = 128) -> SurfaceOperators:
    """Laplacian eigenbasis, masses, gradients, frames and curvature of one mesh (mm)."""
    L, mass = curvature.cotangent_laplacian(mesh)
    vals, vecs = laplacian_eigenpairs(L, mass, min(k_eig, len(mass) - 2))
    normals, frames = tangent_frames(mesh)
    gx, gy = gradient_operators(mesh.vertices, np.asarray(mesh.edges_unique), frames)
    return SurfaceOperators(vertices=np.asarray(mesh.vertices, np.float64),
                            faces=np.asarray(mesh.faces, np.int64), mass=mass, eigenvalues=vals,
                            eigenvectors=vecs, grad_x=gx, grad_y=gy, normals=normals, frames=frames,
                            curvature=curvature.curvature_feature(mesh))
