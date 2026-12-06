"""Active shape model on lateral depth images: the classic image baseline of the benchmark.

The ASM of Cootes et al. (1995), as described by Cootes and Taylor, "Statistical models of appearance for
computer vision" (2004), reimplemented because the ASM landmarks of Fantini et al. (2023) are under restricted
access. It works in the pixel frame of the published depth images: (column, row), 1-based and continuous, the
form in which the landmarks were published.

  shape model    the 2D landmarks of the training ears, aligned by similarities (generalised Procrustes), PCA
                 keeping a fraction of the variance; during the search every coefficient is clamped to three
                 standard deviations of its mode
  profile model  at every landmark and level of a three-level Gaussian pyramid, the derivative of the depth
                 sampled along the normal of the contour, divided by its absolute sum (Cootes' normalisation);
                 mean and covariance over the training ears, the covariance with a small ridge
  search         from the mean of the training shapes in pixel coordinates (every image is framed on the ear
                 canal, so the mean position is a fair start that needs no detector), coarse to fine: each
                 landmark moves to the candidate along its normal whose profile is closest to the model in
                 Mahalanobis distance, and the shape model projects the moved points onto a plausible shape
  image          rendered from the ear mesh with fantini.render_depth, the reproduction of the renderer of the
                 published images, for training and test ears alike; no published image is read
  lifting        as for the labels: the pixel gives x and z, the depth of the nearest pixel gives y, the closest
                 point of the surface is the 3D landmark

The canonical frame of the ear cache shows every ear as a left ear, as the published images do (right ears are
mirrored), so the image is rendered from the cached crop as a left ear and the landmarks are lifted onto that
crop. The crop holds the whole window of the image, so its render matches the render of the head.

The profile length, the search range, the kept variance and the number of iterations are chosen per fold by
cross-validation over the four training folds (`select`, criterion: mean 2D distance in pixels); the other
settings of `Config` are fixed a priori. The resampling policy of the post-processing can be chosen the same
way (`choose_resampling`, criterion: mean 3D distance of the lifted cross-validated fits).
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, replace

import numpy as np
import trimesh
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .. import contours, fantini, folds
from ..config import DERIVED_DIR
from ..schema import SCHEMA

PIXEL_FILE = DERIVED_DIR / "landmarks" / "all.npz"


@dataclass(frozen=True)
class Config:
    """Settings of one ASM. `select` chooses the first four on the training folds unless they are fixed."""
    profile_half: int = 5        # samples on either side of a landmark in the profile model
    search_half: int = 3         # candidate positions on either side of a landmark, per iteration
    var_fraction: float = 0.98   # share of the shape variance kept by the shape model
    iterations: int = 10         # per pyramid level; a level ends earlier only at a fixed point
    levels: int = 3              # pyramid levels; level l has pixels of 2 ** l image pixels
    n_sigma: float = 3.0         # limit of every shape coefficient, in standard deviations of its mode
    ridge: float = 0.05          # added to the diagonal of a profile covariance, times its mean variance


GRID = {"profile_half": (4, 8, 12), "search_half": (2, 4, 6), "var_fraction": (0.70, 0.80, 0.90, 0.95, 0.98),
        "iterations": (5, 15, 30)}


def _complex(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[..., 0] + 1j * X[..., 1]


def _real(z) -> np.ndarray:
    return np.stack([np.real(z), np.imag(z)], axis=-1)


def similarity(source, target) -> tuple[complex, complex]:
    """(a, t) of the 2D similarity z -> a z + t, in complex form, that takes `source` onto `target` in least
    squares; a holds scale and rotation, so the transform never reflects."""
    s, t = _complex(source), _complex(target)
    ms, mt = s.mean(), t.mean()
    a = np.vdot(s - ms, t - mt) / max(np.vdot(s - ms, s - ms).real, 1e-300)
    return complex(a), complex(mt - a * ms)


def transform(X, a: complex, t: complex) -> np.ndarray:
    return _real(a * _complex(X) + t)


def inverse(X, a: complex, t: complex) -> np.ndarray:
    return _real((_complex(X) - t) / a)


def _tangent(Z, mean) -> np.ndarray:
    """Shapes aligned to `mean`, scaled into its tangent space, where every difference from the mean is
    orthogonal to the mean: the scale left over by the alignment does not become a mode of the model."""
    return Z * (np.vdot(mean, mean).real / np.real((Z.conj() * mean).sum(axis=-1, keepdims=True)))


def align(shapes, iterations: int = 100, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Generalised Procrustes analysis with similarities, shapes projected into the tangent space of the mean;
    returns (aligned shapes, mean). The mean is centred, has the mean size of the shapes and the orientation of
    the first one, so shape coefficients stay in pixels; at convergence it is the mean of the aligned shapes."""
    Z = _complex(shapes)
    Z = Z - Z.mean(axis=1, keepdims=True)
    size = float(np.linalg.norm(Z, axis=1).mean())
    ref = Z[0] * size / np.linalg.norm(Z[0])
    mean = ref
    for _ in range(iterations):
        a = (Z.conj() * mean).sum(axis=1) / (np.abs(Z) ** 2).sum(axis=1)
        new = _tangent(a[:, None] * Z, mean).mean(axis=0)
        turn = np.vdot(new, ref)
        new = new * (turn / abs(turn)) * size / np.linalg.norm(new)
        shift = np.linalg.norm(new - mean)
        mean = new
        if shift < tol * size:
            break
    a = (Z.conj() * mean).sum(axis=1) / (np.abs(Z) ** 2).sum(axis=1)
    return _real(_tangent(a[:, None] * Z, mean)), _real(mean)


@dataclass
class ShapeModel2D:
    """Point distribution model: centred mean (m, 2), orthonormal modes (K, 2 m) and their variances (K,)."""
    mean: np.ndarray
    modes: np.ndarray
    variance: np.ndarray

    @classmethod
    def fit(cls, shapes, var_fraction: float = 0.98) -> "ShapeModel2D":
        """PCA of the aligned shapes keeping the fewest modes that explain `var_fraction` of the variance."""
        aligned, mean = align(shapes)
        D = (aligned - mean).reshape(len(aligned), -1)
        _, s, vt = np.linalg.svd(D, full_matrices=False)
        var = s ** 2 / max(len(D) - 1, 1)
        keep = var > 1e-12 * max(var.sum(), 1e-300)
        var, vt = var[keep], vt[keep]
        k = int(np.searchsorted(np.cumsum(var) / var.sum(), var_fraction - 1e-12)) + 1
        return cls(mean=mean, modes=vt[:k], variance=var[:k])

    @property
    def n_modes(self) -> int:
        return len(self.variance)

    def instance(self, b) -> np.ndarray:
        return self.mean + (np.asarray(b, float) @ self.modes).reshape(self.mean.shape)

    def fit_points(self, Y, n_sigma: float | None = 3.0, iterations: int = 30,
                   tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
        """The plausible shape closest to the image points Y (m, 2): (shape in the image, coefficients).

        Pose and coefficients alternate (Cootes and Taylor 2004, section 4.8): the pose aligns the current model
        shape to Y; Y mapped into the model frame and projected into the tangent space of the mean gives the
        coefficients, which are clamped to n_sigma standard deviations (None: no clamp).
        """
        Y = np.asarray(Y, float)
        b = np.zeros(self.n_modes)
        limit = None if n_sigma is None else n_sigma * np.sqrt(self.variance)
        m2 = float(np.sum(self.mean ** 2))
        for _ in range(iterations):
            a, t = similarity(self.instance(b), Y)
            y = inverse(Y, a, t)
            y = y * (m2 / max(float(np.sum(y * self.mean)), 1e-12 * m2))
            new = self.modes @ (y - self.mean).reshape(-1)
            if limit is not None:
                new = np.clip(new, -limit, limit)
            moved = np.max(np.abs(new - b)) if len(b) else 0.0
            b = new
            if moved < tol:
                break
        x = self.instance(b)
        a, t = similarity(x, Y)
        return transform(x, a, t), b


def pyramid(image, levels: int) -> list[np.ndarray]:
    """Gaussian pyramid: each level smooths the one below (sigma 1 pixel) and keeps every second pixel, so
    pixel j of level l + 1 lies on pixel 2 j of level l."""
    out = [np.asarray(image, float)]
    for _ in range(levels - 1):
        out.append(gaussian_filter(out[-1], 1.0, mode="nearest")[::2, ::2])
    return out


def normals(X, schema=SCHEMA) -> np.ndarray:
    """Unit normal of the contour at every landmark: the tangent of `schema.tangents` turned by 90 degrees."""
    T = schema.tangents(X)
    return np.stack([-T[..., 1], T[..., 0]], axis=-1)


def sample(level_image, X, N, level: int, half: int) -> np.ndarray:
    """Depth at 2 half + 1 points along the normals N of the landmarks X (pixels of the full image), one pixel
    of the level apart: (m, 2 half + 1)."""
    j = np.arange(-half, half + 1, dtype=float)
    P = (np.asarray(X, float) - 1.0)[:, None, :] / 2 ** level + j[None, :, None] * np.asarray(N)[:, None, :]
    g = map_coordinates(level_image, [P[..., 1].ravel(), P[..., 0].ravel()], order=1, mode="nearest")
    return g.reshape(P.shape[:2])


def features(g) -> np.ndarray:
    """Derivative of the profiles along their last axis, divided by its absolute sum."""
    d = np.diff(g, axis=-1)
    return d / (np.abs(d).sum(axis=-1, keepdims=True) + 1e-6)


@dataclass
class ProfileModel:
    """Mean (m, 2 half) and inverse covariance (m, 2 half, 2 half) of the profile features, per level."""
    half: int
    mean: list
    inv_cov: list

    @classmethod
    def fit(cls, pyramids, shapes, half: int, levels: int, ridge: float = 0.05) -> "ProfileModel":
        means, invs = [], []
        for level in range(levels):
            F = np.stack([features(sample(p[level], X, normals(X), level, half))
                          for p, X in zip(pyramids, shapes)])
            mu = F.mean(axis=0)
            D = F - mu
            C = np.einsum("nmi,nmj->mij", D, D) / max(len(F) - 1, 1)
            reg = ridge * np.trace(C, axis1=1, axis2=2) / C.shape[-1] + 1e-12
            C = C + reg[:, None, None] * np.eye(C.shape[-1])
            means.append(mu)
            invs.append(np.linalg.inv(C))
        return cls(half=half, mean=means, inv_cov=invs)

    def suggest(self, level_image, X, level: int, search_half: int) -> tuple[np.ndarray, np.ndarray]:
        """Every landmark moved to the candidate along its normal (search_half on either side, one pixel of the
        level apart) whose profile has the smallest Mahalanobis distance; returns (points, steps taken)."""
        N = normals(X)
        g = sample(level_image, X, N, level, self.half + search_half)
        W = sliding_window_view(g, 2 * self.half + 1, axis=-1)            # (m, 2 search_half + 1, 2 half + 1)
        D = features(W) - self.mean[level][:, None, :]
        cost = np.einsum("mpi,mij,mpj->mp", D, self.inv_cov[level], D)
        step = np.argmin(cost, axis=1) - search_half
        return np.asarray(X, float) + (step * 2.0 ** level)[:, None] * N, step


@dataclass
class ASM:
    """A trained active shape model."""
    shape: ShapeModel2D
    profiles: ProfileModel
    start: np.ndarray            # (m, 2) mean of the training shapes, pixels
    config: Config

    @classmethod
    def train(cls, pyramids, shapes, config: Config = Config()) -> "ASM":
        shapes = np.asarray(shapes, float)
        profiles = ProfileModel.fit(pyramids, shapes, config.profile_half, config.levels, config.ridge)
        return cls(shape=ShapeModel2D.fit(shapes, config.var_fraction), profiles=profiles,
                   start=shapes.mean(axis=0), config=config)

    def search(self, image, start=None) -> np.ndarray:
        """Landmarks (m, 2) found in a depth image (or its pyramid), from `start` or the mean training shape.

        Every level runs `iterations` rounds of profile search and shape constraint. Cootes' rule of ending a
        level once most landmarks stay within the central half of their search range is not used: it ends a
        level while the shape is still drifting a little each round. A level ends early only at a fixed point
        (no landmark moved by 1e-6 pixel), where further rounds would change nothing.
        """
        cfg = self.config
        pyr = image if isinstance(image, list) else pyramid(image, cfg.levels)
        X, _ = self.shape.fit_points(self.start if start is None else start, cfg.n_sigma)
        for level in reversed(range(cfg.levels)):
            for _ in range(cfg.iterations):
                Y, _ = self.profiles.suggest(pyr[level], X, level, cfg.search_half)
                new, _ = self.shape.fit_points(Y, cfg.n_sigma)
                moved = float(np.abs(new - X).max())
                X = new
                if moved < 1e-6:
                    break
        return X


def pixel_error(A, B) -> float:
    """Mean distance in pixels between two sets of 2D landmarks."""
    return float(np.linalg.norm(np.asarray(A, float) - np.asarray(B, float), axis=-1).mean())


def select(pyramids, shapes, groups, grid=GRID,
           base: Config = Config()) -> tuple[Config, list[dict], np.ndarray]:
    """Settings of `grid` with the smallest mean pixel error in cross-validation over `groups`.

    The groups are the outer folds of the training ears, so every split keeps whole subjects apart. Settings
    that the grid does not list keep their value in `base`. Returns the chosen config, the table of all
    settings and the cross-validated fits (n, m, 2) of the shapes under the chosen settings.
    """
    shapes, groups = np.asarray(shapes, float), np.asarray(groups)
    names = ("profile_half", "search_half", "var_fraction", "iterations")
    if set(grid) - set(names):
        raise ValueError(f"cannot select {sorted(set(grid) - set(names))}")
    if len(np.unique(groups)) < 2:
        raise ValueError("cross-validation needs training ears of at least two folds")
    full = {k: tuple(grid.get(k, (getattr(base, k),))) for k in names}
    combos = [dict(zip(full, v)) for v in itertools.product(*full.values())]
    fits = np.zeros((len(combos), *shapes.shape))
    for g in np.unique(groups):
        tr, te = np.flatnonzero(groups != g), np.flatnonzero(groups == g)
        start = shapes[tr].mean(axis=0)
        pdms = {f: ShapeModel2D.fit(shapes[tr], f) for f in full["var_fraction"]}
        pms = {h: ProfileModel.fit([pyramids[i] for i in tr], shapes[tr], h, base.levels, base.ridge)
               for h in full["profile_half"]}
        for c, combo in enumerate(combos):
            cfg = replace(base, **combo)
            model = ASM(pdms[cfg.var_fraction], pms[cfg.profile_half], start, cfg)
            for i in te:
                fits[c, i] = model.search(pyramids[i])
    mean = np.linalg.norm(fits - shapes, axis=-1).mean(axis=(1, 2))
    table = [{**combo, "pixel_error": round(float(e), 4)} for combo, e in zip(combos, mean)]
    best = int(np.argmin(mean))
    return replace(base, **combos[best]), table, fits[best]


def choose_resampling(fits, images, meshes, labels, groups,
                      policies=contours.POLICIES) -> tuple[str, dict[str, float]]:
    """The resampling policy with the smallest mean 3D error over the cross-validated fits of the training ears.

    `fits` are 2D results of the training ears, each from a model that did not see its ear (`select`); they
    are lifted onto their ears and post-processed under every policy, the learned positions coming from the
    labels (n, n_landmarks, 3, canonical frame) of the other groups. Returns the policy and the error of each.
    """
    groups, labels = np.asarray(groups), np.asarray(labels, float)
    lifted = [lift(x, img, mesh) for x, img, mesh in zip(fits, images, meshes)]
    errors = {}
    for policy in policies:
        err = np.zeros(len(lifted))
        for g in np.unique(groups):
            tr, te = np.flatnonzero(groups != g), np.flatnonzero(groups == g)
            r = contours.Resampler.fit(policy, labels[tr] if policy == "learned" else None)
            for i in te:
                err[i] = np.linalg.norm(contours.refine(lifted[i], meshes[i], r) - labels[i], axis=-1).mean()
        errors[policy] = round(float(err.mean()), 4)
    return min(errors, key=errors.get), errors


def pixel_labels(ears, path=PIXEL_FILE) -> np.ndarray:
    """Published 2D landmarks (n, n_landmarks, 2) of the ears: (column, row), 1-based, right ears as seen in
    their mirrored image. Every ear is reported to the fold guard before the file is opened."""
    ears = list(ears)
    for e in ears:
        folds.label_access(e)
    with np.load(path) as z:
        names = [str(n) for n in z["names"]]
        pix = z["pixel"]
    return np.stack([pix[names.index(e)] for e in ears]).astype(float)


def train_fold(fold: int, ears, images: dict, grid=GRID, config: Config | None = None,
               read=pixel_labels) -> tuple[ASM, list[dict], np.ndarray]:
    """The ASM of one fold, built inside its guard from the labels of the training ears `ears`.

    `images` maps an ear to its depth image. The settings come from `select` over the training folds of the
    ears, or are `config` when given, which is then cross-validated alone. Returns the model, the selection
    table and the cross-validated 2D fits of the training ears under the settings of the model.
    """
    with folds.guard(fold):
        shapes = read(ears)
        base = config or Config()
        pyramids = [pyramid(images[e], base.levels) for e in ears]
        groups = [folds.fold_of_ear(e) for e in ears]
        base, table, fits = select(pyramids, shapes, groups, grid if config is None else {}, base)
        return ASM.train(pyramids, shapes, base), table, fits


def fill_empty(image) -> np.ndarray:
    """Empty (non-finite) pixels take the value of the nearest valid one: the renderer leaves the outermost rows
    and columns empty, where the published images have values."""
    img = np.asarray(image, float)
    empty = ~np.isfinite(img)
    if not empty.any():
        return img.copy()
    idx = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return img[tuple(idx)]


def render(vertices_mm, side: str = "left") -> np.ndarray:
    """Depth image (IMG_H, IMG_W) in mm of a mesh given in mm, as the published images were made."""
    return fill_empty(fantini.render_depth(np.asarray(vertices_mm, float) / 1000.0, side) * 1000.0)


def lift(pixels, depth_mm, mesh: trimesh.Trimesh, side: str = "left") -> np.ndarray:
    """3D points (mm, frame of `mesh`) of image positions, made as the labels were made.

    The position gives x and z, the depth of the nearest pixel gives |y|, and the closest point of the surface
    is the result. With the canonical crop of a right ear, its image and side 'left', the result is in the
    canonical frame.
    """
    P = np.asarray(pixels, float)
    x, z = fantini.pixel_to_xz(P[:, 0], P[:, 1])
    col = np.clip(np.floor(P[:, 0] + 0.5).astype(int) - 1, 0, fantini.IMG_W - 1)
    row = np.clip(np.floor(P[:, 1] + 0.5).astype(int) - 1, 0, fantini.IMG_H - 1)
    Q = np.c_[1000.0 * x, fantini.side_sign(side) * np.asarray(depth_mm, float)[row, col], 1000.0 * z]
    closest, _, _ = trimesh.proximity.closest_point(mesh, Q)
    return np.asarray(closest)


def describe(model: ASM) -> dict:
    """What a trained ASM holds, for the results file."""
    return {"config": asdict(model.config), "shape_modes": model.shape.n_modes,
            "shape_sd_px": np.sqrt(model.shape.variance[:5]).round(3).tolist(),
            "mean_size_px": round(float(np.linalg.norm(model.shape.mean)), 3)}
