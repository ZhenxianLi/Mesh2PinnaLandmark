"""Geometry of the lateral pinna depth images of Fantini et al. (2024).

The images were rendered from the HUTUBS head meshes by mesh2image_HUTUBS.m in
github.com/DavideFantini/pinna-anthropometry-extraction (MIT licence). Mesh units are metres. The script keeps
the vertices with x in (-0.04, 0.03) and z in (-0.0375, 0.0425), separates the left (y > 0) and the right
(y < 0) ear, and maps a vertex (x, y, z) to the image plane (u, v) = (-x, z) with depth |y|; the right ear is
therefore seen mirrored, in the orientation of the left one. Pixel centres are the nodes of two linspace grids,
140 columns over u in [-0.03, 0.04] and 160 rows over v in [-0.0375, 0.0425]; row 1 of the stored array is the
lowest v. In every cell between nodes the vertex with the largest depth is kept, the depth is interpolated at
the nodes, the image is closed with a 3 x 3 structuring element, and holes are set to 0.

Landmarks are stored as (column, row) with 1-based, continuous values, plus the depth read from the image at
the nearest pixel.
"""
from __future__ import annotations

import numpy as np

IMG_W, IMG_H = 140, 160
U_LIM = (-0.03, 0.04)          # columns: u = -x, metres
V_LIM = (-0.0375, 0.0425)      # rows: v = z, metres
DU = (U_LIM[1] - U_LIM[0]) / (IMG_W - 1)
DV = (V_LIM[1] - V_LIM[0]) / (IMG_H - 1)


def side_sign(side: str) -> int:
    if side not in ("left", "right"):
        raise ValueError(f"side must be left or right, not {side!r}")
    return 1 if side == "left" else -1


def pixel_to_xz(col, row):
    """Mesh x and z (metres) of 1-based, continuous image coordinates."""
    u = U_LIM[0] + (np.asarray(col, float) - 1.0) * DU
    v = V_LIM[0] + (np.asarray(row, float) - 1.0) * DV
    return -u, v


def xz_to_pixel(x, z):
    """Inverse of pixel_to_xz."""
    col = 1.0 + (-np.asarray(x, float) - U_LIM[0]) / DU
    row = 1.0 + (np.asarray(z, float) - V_LIM[0]) / DV
    return col, row


def image_plane(V, side: str):
    """(u, v, depth) of the vertices that the script keeps for one ear."""
    V = np.asarray(V, float)
    s = side_sign(side)
    keep = ((V[:, 0] > -U_LIM[1]) & (V[:, 0] < -U_LIM[0]) & (V[:, 2] > V_LIM[0]) & (V[:, 2] < V_LIM[1])
            & (s * V[:, 1] > 0))
    W = V[keep]
    return -W[:, 0], W[:, 2], np.abs(W[:, 1])


def render_depth(V, side: str) -> np.ndarray:
    """Depth image (IMG_H, IMG_W) in metres, following the steps of the script; holes are NaN.

    The script interpolates with natural neighbours; this uses linear interpolation on the Delaunay
    triangulation of the kept vertices. Both are exact at the vertices and differ slightly between them.
    """
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import grey_closing

    u, v, d = image_plane(V, side)
    cu = np.floor((u - U_LIM[0]) / DU).astype(int)
    cv = np.floor((v - V_LIM[0]) / DV).astype(int)
    ok = (cu >= 0) & (cu < IMG_W - 1) & (cv >= 0) & (cv < IMG_H - 1)
    u, v, d = u[ok], v[ok], d[ok]
    cell = cv[ok] * (IMG_W - 1) + cu[ok]
    order = np.lexsort((-d, cell))                       # per cell, the largest depth first
    first = np.ones(order.size, bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    k = order[first]
    qu, qv = np.meshgrid(U_LIM[0] + np.arange(IMG_W) * DU, V_LIM[0] + np.arange(IMG_H) * DV)
    img = LinearNDInterpolator(np.c_[u[k], v[k]], d[k])(qu, qv)
    hole = np.isnan(img)
    closed = grey_closing(np.where(hole, 0.0, img), size=(3, 3))
    closed[hole] = np.nan
    return closed


def compare_images(a: np.ndarray, b: np.ndarray) -> dict:
    """Agreement of two depth images on the pixels that are valid, with valid neighbours, in both."""
    from scipy.ndimage import binary_erosion

    valid = np.isfinite(a) & np.isfinite(b) & (np.nan_to_num(a) > 0) & (np.nan_to_num(b) > 0)
    inner = binary_erosion(valid, np.ones((3, 3), bool))
    if inner.sum() < 10:
        return {"n": int(inner.sum()), "r": float("nan"), "median_abs_mm": float("nan"), "p95_abs_mm": float("nan")}
    x, y = a[inner], b[inner]
    diff = np.abs(x - y) * 1000.0
    return {"n": int(inner.sum()), "r": float(np.corrcoef(x, y)[0, 1]),
            "median_abs_mm": float(np.median(diff)), "p95_abs_mm": float(np.percentile(diff, 95))}


def cast(mesh, x, z, side: str):
    """First intersection of rays parallel to y that come from outside the head on the side of the ear.

    This is the surface point that the depth image shows at (x, z). Returns points (n, 3) in metres, NaN where a
    ray misses the mesh.
    """
    x = np.atleast_1d(np.asarray(x, float))
    z = np.atleast_1d(np.asarray(z, float))
    s = side_sign(side)
    origins = np.c_[x, np.full(x.shape, s * 1.0), z]
    dirs = np.tile([0.0, -float(s), 0.0], (x.size, 1))
    loc, ray, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    P = np.full((x.size, 3), np.nan)
    P[ray] = loc
    return P


def lift(mesh, col, row, side: str):
    """3D surface points (metres) of landmarks given in image coordinates; NaN where a ray misses."""
    x, z = pixel_to_xz(col, row)
    return cast(mesh, x, z, side)


def search_neighbourhood(mesh, col: float, row: float, side: str, ref_depth: float,
                         tol: float = 0.0015, radius_px: float = 1.0, step_px: float = 0.25):
    """Surface point near (col, row) whose depth lies within `tol` of `ref_depth` (metres).

    Rays are cast on a square grid of sub-pixel offsets. Among the hits within the tolerance the one closest to
    the original position is returned; if none is within the tolerance, the hit with the closest depth.
    Returns (point, offset in pixels, status) with status "near", "closest" or "miss".
    """
    steps = np.arange(-radius_px, radius_px + 1e-9, step_px)
    dc, dr = [a.ravel() for a in np.meshgrid(steps, steps)]
    P = lift(mesh, col + dc, row + dr, side)
    hit = np.isfinite(P[:, 0])
    if not hit.any():
        return np.full(3, np.nan), (0.0, 0.0), "miss"
    depth_err = np.abs(np.abs(P[:, 1]) - ref_depth)
    dist = np.hypot(dc, dr)
    near = hit & (depth_err <= tol)
    if near.any():
        k = np.flatnonzero(near)[np.argmin(dist[near])]
        return P[k], (float(dc[k]), float(dr[k])), "near"
    k = np.flatnonzero(hit)[np.argmin(depth_err[hit])]
    return P[k], (float(dc[k]), float(dr[k])), "closest"
