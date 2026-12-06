"""The landmark shape model as a regulariser of the combined image-line estimate, and the similarity alignment
of the canonical pose.

The model is a PCA over the training labels after a generalised Procrustes alignment with scale
(`pinna205.shape.ShapeModel`). An estimate is aligned onto the model mean by a similarity transform, its
coefficients are fitted with a ridge penalty lam * b^2 / variance and per-landmark observation weights, and the
fitted shape is mapped back; the penalty and the weights let well-observed landmarks pull the fit while poorly
observed ones follow the shape model.
"""
from __future__ import annotations

import numpy as np

from ..shape import Rigid, ShapeModel, align, generalized_procrustes, procrustes


def build_ssm(labels, n_components: int) -> ShapeModel:
    """Shape model of a stack of labels (n, K, 3); at most n - 1 components carry variance."""
    labels = np.asarray(labels, float)
    return ShapeModel.fit(labels, min(int(n_components), len(labels) - 1), allow_scale=True)


def fit_ssm(X, model: ShapeModel, K: int, lam: float = 0.0, weights=None) -> np.ndarray:
    """Soft fit of the first K components to an estimate X (n_landmarks, 3), in the frame of X; K = 0 leaves X
    as it is."""
    X = np.asarray(X, float)
    K = min(int(K), model.n_components)
    if K <= 0:
        return X.copy()
    t = procrustes(X, model.mean, allow_scale=True)
    r = (t.apply(X) - model.centre).reshape(-1)
    P = model.components[:K]
    w3 = np.ones(r.size) if weights is None else np.repeat(np.asarray(weights, float), 3)
    A = (P * w3) @ P.T
    if lam > 0:
        A = A + lam * np.diag(1.0 / np.maximum(model.variance[:K], 1e-12))
    b = np.linalg.solve(A, (P * w3) @ r)
    return t.inverse().apply(model.centre + (b @ P).reshape(model.mean.shape))


def similarity(source, target) -> Rigid:
    """Similarity transform (Umeyama) taking `source` onto `target`."""
    return procrustes(source, target, allow_scale=True)


def reference_shape(shapes) -> np.ndarray:
    """Generalised Procrustes mean (with scale) of a stack of shapes (n, K, 3), put at their average place,
    orientation and size.

    The reference fixes the canonical pose. Placed where the ears lie on average in the crop frame, the poses
    that move the ears onto it are as small as they can be, and the canonical renders stay inside the frames of
    the views; the result also does not depend on the order of the shapes.
    """
    S = np.asarray(shapes, float)
    _, mean = generalized_procrustes(S, allow_scale=True)
    ref = align(mean, S.mean(axis=0), allow_scale=True)
    c = ref.mean(axis=0)
    size = np.mean([np.linalg.norm(s - s.mean(axis=0)) for s in S]) / np.linalg.norm(ref - c)
    return c + (ref - c) * size
