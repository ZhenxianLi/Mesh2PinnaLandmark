"""Closed boundary-element mesh of one head, refined around one ear, and the element that radiates as the source.

The HUTUBS meshes (all 58 published heads checked) hold the head and the neck, without shoulders (|y| at most
109 mm), each as one closed surface (watertight, one component, consistent winding). The neck ends in a
rounded closure, not in a planar cut: 1 mm above its lowest point the horizontal section measures 0.2-3.2 cm^2,
10 mm above it 5-33 cm^2. On the 55 included subjects the lowest point lies between z = -194 and -134 mm
(median -167), the top between 127 and 170 mm; median edge lengths are 0.7-1.7 mm, and 37 heads have a few
faces of zero area (at most 24). So no neck cut and no cap are needed and none is made by default: a cut at
a fixed height would shorten the necks of some subjects and leave others whole. `z_cut` remains for meshes
with a torso; it removes everything below that height and closes each section with a planar quality
triangulation (minimum angle 28 deg, area at most 20 mm^2, no new point on the rim), because a remeshed cap
can hold slivers that NumCalc's near-singular integration rejects.

The mesh is remeshed isotropically, to edges of 2 mm within 45 mm of the centroid of the ear's landmarks and
5 mm elsewhere, cleaned (faces of zero area and edges shorter than 0.1 mm collapsed, flat faces where the two
resolutions meet flipped) and checked: closed, consistent winding, positive volume, no unreferenced vertex
(NumCalc refuses isolated nodes) and no face of aspect ratio 60 or more. The ear canals of HUTUBS heads are
closed a few mm inside the pinna. The source element is found by rays cast towards the head along the
interaural axis from 37 points on a disc of radius 3 mm: of their first hits, the one at the 10th percentile of
depth from the inside. On the 110 included ears (published meshes) that hit lies a median 4.1 mm medial to the
innermost landmark (5th-95th percentile 2.3-6.8 mm) on a face turned outwards (normal within 50 deg of the
axis); where only a few rays enter a narrow canal it falls on the concha floor next to it. pymeshlab, triangle
and networkx are imported only here.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

FINE, COARSE, R_FINE = 2.0, 5.0, 45.0       # mm
MAX_ASPECT = 60.0
MIN_EDGE = 0.1                              # mm; shorter edges are collapsed after the remeshing
CANAL_DISC = (1.0, 2.0, 3.0)                # radii of the ray rings, mm
CANAL_DEPTH_QUANTILE = 0.1


@dataclass
class BemMesh:
    """Prepared mesh in mm, head frame; `canal_face` radiates for the ear `ear`."""
    vertices: np.ndarray
    faces: np.ndarray
    canal_face: int
    canal_point: np.ndarray
    ear_centroid: np.ndarray
    ear: str

    @property
    def side(self) -> str:
        return self.ear.rsplit("_", 1)[1]

    def trimesh(self, vertices=None) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.vertices if vertices is None else vertices, self.faces, process=False)

    def canal_area(self, vertices=None) -> float:
        """Area of the source element in mm^2 (for a warped variant, with its vertices)."""
        V = self.vertices if vertices is None else np.asarray(vertices, float)
        a, b, c = V[self.faces[self.canal_face]]
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a)))

    def save(self, path) -> None:
        np.savez_compressed(path, vertices=self.vertices, faces=self.faces, canal_face=self.canal_face,
                            canal_point=self.canal_point, ear_centroid=self.ear_centroid, ear=self.ear)

    @classmethod
    def load(cls, path) -> "BemMesh":
        z = np.load(Path(path))
        return cls(z["vertices"].astype(float), z["faces"].astype(np.int64), int(z["canal_face"]),
                   z["canal_point"].astype(float), z["ear_centroid"].astype(float), str(z["ear"]))


def aspect(mesh: trimesh.Trimesh) -> np.ndarray:
    """Squared longest edge over the area, scaled to 1 for an equilateral triangle."""
    el = np.linalg.norm(mesh.vertices[mesh.faces][:, [1, 2, 0]] - mesh.vertices[mesh.faces], axis=2)
    return el.max(1) ** 2 / (4.0 / np.sqrt(3.0) * np.maximum(mesh.area_faces, 1e-300))


def collapse_degenerate(V, F, eps: float = 1e-6, min_edge: float = MIN_EDGE):
    """Merge the shortest edge of every face of (almost) zero area or with an edge shorter than `min_edge` (mm),
    until none is left; keeps the mesh closed. The remesher can leave two vertices a micrometre apart, and the
    two faces on that edge are slivers that NumCalc cannot integrate."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    for _ in range(50):
        a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        shortest = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).min(axis=1)
        bad = np.flatnonzero((a < eps) | (shortest < min_edge))
        if not len(bad):
            break
        parent = np.arange(len(V))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for f in F[bad]:
            i, j = min(((f[0], f[1]), (f[1], f[2]), (f[2], f[0])), key=lambda e: np.linalg.norm(V[e[0]] - V[e[1]]))
            parent[root(j)] = root(i)
        F = np.array([[root(i) for i in f] for f in F])
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F


def flip_caps(V, F, threshold: float = MAX_ASPECT / 2, rounds: int = 10):
    """Flip the longest edge of every face of aspect ratio above `threshold` whose neighbour across that edge
    allows it: the two faces become the two of the other diagonal when both keep their orientation and the worse
    of the two improves. Such flat faces, with one angle near 180 deg, appear where the fine and the coarse
    remeshing meet; collapsing an edge does not remove them."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64).copy()

    def asp(tri):
        el = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        return el.max(1) ** 2 / (4.0 / np.sqrt(3.0) * np.maximum(area, 1e-300))

    for _ in range(rounds):
        bad = np.flatnonzero(asp(V[F]) > threshold)
        if not len(bad):
            break
        owner = {}
        for i, f in enumerate(F):
            for k in range(3):
                owner.setdefault((f[k], f[(k + 1) % 3]), i)
        changed = set()
        for i in bad:
            if i in changed:
                continue
            f = F[i]
            k = int(np.argmax(np.linalg.norm(V[f[[1, 2, 0]]] - V[f], axis=1)))
            a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            j = owner.get((b, a))
            if j is None or j in changed:
                continue
            d = next(v for v in F[j] if v != a and v != b)
            if (c, d) in owner or (d, c) in owner or c == d:
                continue
            new = np.array([[c, a, d], [c, d, b]])
            old_n = np.cross(V[b] - V[a], V[c] - V[a]) + np.cross(V[a] - V[b], V[d] - V[b])
            n = np.cross(V[new[:, 1]] - V[new[:, 0]], V[new[:, 2]] - V[new[:, 0]])
            if (n @ old_n <= 0).any() or asp(V[new]).max() >= asp(V[F[[i, j]]]).max():
                continue
            F[i], F[j] = new
            changed.update((i, j))
        if not changed:
            break
    return V, F


def cap_loops(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close any boundary loop left by the cleaning with a fan around its centroid, winding-consistent."""
    import networkx as nx
    directed = defaultdict(int)
    for f in mesh.faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            directed[(a, b)] += 1
    border = [(a, b) for (a, b) in directed if (b, a) not in directed]
    if not border:
        return mesh
    V, new = mesh.vertices.copy(), []
    G = nx.Graph()
    G.add_edges_from(border)
    for comp in nx.connected_components(G):
        V = np.vstack([V, mesh.vertices[list(comp)].mean(0)])
        new += [(b, a, len(V) - 1) for (a, b) in border if a in comp]
    return trimesh.Trimesh(V, np.vstack([mesh.faces, np.array(new)]), process=False)


def clean(V, F) -> trimesh.Trimesh:
    m = trimesh.Trimesh(V, F, process=True)
    V, F = flip_caps(*collapse_degenerate(m.vertices, m.faces))
    m = trimesh.Trimesh(V, F, process=True)
    m.remove_unreferenced_vertices()
    m = cap_loops(m)
    return trimesh.Trimesh(m.vertices, m.faces, process=True)


def boundary_loops(F) -> list[list[int]]:
    nxt = {}
    edges = {(int(a), int(b)) for f in F for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    for a, b in edges:
        if (b, a) not in edges:
            nxt[a] = b
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, cur = [s], nxt[s]
        seen.add(s)
        while cur != s:
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        loops.append(loop)
    return loops


def rebuild_cap(mesh: trimesh.Trimesh, z_cut: float, max_area: float = 20.0) -> trimesh.Trimesh:
    """Replace the faces of the cut plane by a planar quality triangulation of each section."""
    import triangle
    V, F = mesh.vertices.copy(), mesh.faces.copy()
    capf = np.all(V[F][:, :, 2] < z_cut + 0.5, axis=1)
    if not capf.any():
        return mesh
    F = F[~capf]
    V2, newF = V, [F]
    for lp in boundary_loops(F):
        loop = np.array(lp)
        if len(loop) < 3:
            continue
        seg = np.c_[np.arange(len(loop)), (np.arange(len(loop)) + 1) % len(loop)]
        T = triangle.triangulate({"vertices": V[loop][:, :2], "segments": seg}, f"pq28Ya{max_area}")
        if not np.allclose(T["vertices"][:len(loop)], V[loop][:, :2]):
            raise RuntimeError("the cap triangulation moved points of the rim")
        inner = T["vertices"][len(loop):]
        idx = np.r_[loop, len(V2) + np.arange(len(inner))]
        V2 = np.vstack([V2, np.c_[inner, np.full(len(inner), V[loop][:, 2].mean())]])
        newF.append(idx[T["triangles"]])
    out = trimesh.Trimesh(V2, np.vstack(newF), process=False)
    trimesh.repair.fix_winding(out)
    trimesh.repair.fix_normals(out)
    out.remove_unreferenced_vertices()
    return out


def _pure(x):
    import pymeshlab as ml
    return ml.PureValue(x) if hasattr(ml, "PureValue") else ml.AbsoluteValue(x)


def remesh(V, F, centre, fine: float = FINE, coarse: float = COARSE, r_fine: float = R_FINE,
           z_cut: float | None = None) -> trimesh.Trimesh:
    """Graded isotropic remeshing of a closed head mesh (mm); optional cut below `z_cut`."""
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(V, float), face_matrix=np.asarray(F, np.int32)))
    if z_cut is not None:
        ms.compute_selection_by_condition_per_vertex(condselect=f"z < {z_cut}")
        ms.meshing_remove_selected_vertices()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_remove_null_faces()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=200000, selfintersection=False)
    c = np.asarray(centre, float)
    r2 = f"(x-({c[0]}))*(x-({c[0]}))+(y-({c[1]}))*(y-({c[1]}))+(z-({c[2]}))*(z-({c[2]}))"
    for cond, length, iterations in ((f"{r2} >= {r_fine ** 2}", coarse, 6), (f"{r2} < {r_fine ** 2}", fine, 8)):
        ms.compute_selection_by_condition_per_vertex(condselect=cond)
        ms.compute_selection_transfer_vertex_to_face()
        ms.meshing_isotropic_explicit_remeshing(targetlen=_pure(length), selectedonly=True, iterations=iterations)
    ms.set_selection_none()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_null_faces()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=200000)
    ms.meshing_close_holes(maxholesize=200000, selfintersection=False)
    m = ms.current_mesh()
    out = clean(m.vertex_matrix(), m.face_matrix())
    trimesh.repair.fix_normals(out)
    if z_cut is not None:
        out = rebuild_cap(out, z_cut)
    return out


def check(mesh: trimesh.Trimesh, max_aspect: float = MAX_ASPECT) -> dict:
    """Quality figures of a mesh for NumCalc; raises when the mesh cannot be solved."""
    asp = aspect(mesh)
    q = {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
         "aspect_p99": float(np.percentile(asp, 99)), "aspect_max": float(asp.max()),
         "edge_min_mm": float(mesh.edges_unique_length.min()), "edge_max_mm": float(mesh.edges_unique_length.max()),
         "area_min_mm2": float(mesh.area_faces.min()), "watertight": bool(mesh.is_watertight),
         "winding_consistent": bool(mesh.is_winding_consistent), "volume_cm3": float(mesh.volume / 1e3)}
    problems = [k for k, bad in (("slivers", q["aspect_max"] >= max_aspect),
                                 ("unreferenced vertices", len(np.unique(mesh.faces)) != len(mesh.vertices)),
                                 ("not closed", not (q["watertight"] and q["winding_consistent"])),
                                 ("negative volume", mesh.volume <= 0),
                                 ("degenerate faces", q["area_min_mm2"] <= 1e-6)) if bad]
    if problems:
        raise ValueError(f"mesh not fit for NumCalc: {', '.join(problems)} ({q})")
    return q


def canal_face(mesh: trimesh.Trimesh, side: str) -> tuple[int, np.ndarray]:
    """Source element at the blocked ear canal of `side`, and the hit point (mm)."""
    s = 1.0 if side == "left" else -1.0
    rr, aa = np.meshgrid((0.0, *CANAL_DISC), np.linspace(0, 2 * np.pi, 12, endpoint=False))
    xz = np.unique(np.round(np.c_[(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()], 6), axis=0)
    origins = np.c_[xz[:, 0], np.full(len(xz), s * 1000.0), xz[:, 1]]
    loc, _, tri = mesh.ray.intersects_location(origins, np.tile([0.0, -s, 0.0], (len(xz), 1)), multiple_hits=False)
    if not len(loc):
        raise ValueError("no ray reached the ear canal")
    k = np.argsort(s * loc[:, 1])[int(CANAL_DEPTH_QUANTILE * (len(loc) - 1))]
    return int(tri[k]), loc[k]


def prepare(head: trimesh.Trimesh, landmarks, ear: str, z_cut: float | None = None, **kw) -> tuple[BemMesh, dict]:
    """BEM mesh of `head` (mm, head frame) refined around the ear whose landmarks (head frame) are given."""
    centre = np.asarray(landmarks, float).mean(0)
    m = remesh(head.vertices, head.faces, centre, z_cut=z_cut, **kw)
    q = check(m)
    face, point = canal_face(m, ear.rsplit("_", 1)[1])
    q.update(canal_face=face, canal_point_mm=np.round(point, 3).tolist(),
             canal_area_mm2=float(m.area_faces[face]), z_cut_mm=z_cut)
    return BemMesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), face, point, centre, ear), q


def surface_deviation(reference: trimesh.Trimesh, mesh: trimesh.Trimesh, centre, radius: float = 20.0) -> dict:
    """Distances (mm) from the vertices of `reference` within `radius` of `centre` to the surface of `mesh`:
    how much of the pinna geometry the remeshing kept."""
    V = reference.vertices[np.linalg.norm(reference.vertices - np.asarray(centre), axis=1) < radius]
    _, d, _ = trimesh.proximity.closest_point(mesh, V)
    return {"points": int(len(V)), "median_mm": float(np.median(d)), "p95_mm": float(np.percentile(d, 95)),
            "max_mm": float(d.max())}
