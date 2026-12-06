"""Unpack the HUTUBS head meshes and record their geometry.

    python scripts/data/01_unpack_hutubs.py

Writes meshes to raw/hutubs/meshes/<subject>.ply (subject = pp01 ... pp96) and derived/hutubs/inventory.json
with, per mesh, the vertex and face counts, the bounding box, watertightness, the number of connected parts and
the edge lengths over the whole head and in the two pinna regions (the window of the depth images).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile

import numpy as np
import trimesh

from pinna205 import fantini
from pinna205.config import DERIVED_DIR, RAW_DIR
from pinna205.provenance import file_hash, record


def subject_id(name: str) -> str:
    m = re.search(r"pp(\d+)_", name)
    if not m:
        raise ValueError(f"no subject number in {name}")
    return f"pp{int(m.group(1)):02d}"


def pinna_region(V, side):
    s = fantini.side_sign(side)
    return ((V[:, 0] > -fantini.U_LIM[1]) & (V[:, 0] < -fantini.U_LIM[0]) & (V[:, 2] > fantini.V_LIM[0])
            & (V[:, 2] < fantini.V_LIM[1]) & (s * V[:, 1] > 0.03))


def edge_stats(lengths):
    if lengths.size == 0:
        return {"n": 0}
    return {"n": int(lengths.size), "median_mm": float(np.median(lengths) * 1000),
            "p95_mm": float(np.percentile(lengths, 95) * 1000), "max_mm": float(lengths.max() * 1000)}


def main() -> int:
    archive = RAW_DIR / "hutubs" / "3D_head_meshes.zip"
    out_dir = RAW_DIR / "hutubs" / "meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = sorted(n for n in z.namelist() if n.lower().endswith(".ply"))
        for n in members:
            dest = out_dir / f"{subject_id(n.split('/')[-1])}.ply"
            if not dest.exists():
                with z.open(n) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    inventory = {}
    for path in sorted(out_dir.glob("pp*.ply")):
        mesh = trimesh.load(path, process=False)
        V, E = mesh.vertices, mesh.edges_unique
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        parts = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
        row = {"file": path.name, "sha256": file_hash(path), "vertices": int(len(V)), "faces": int(len(mesh.faces)),
               "bounds_min": V.min(0).round(5).tolist(), "bounds_max": V.max(0).round(5).tolist(),
               "watertight": bool(mesh.is_watertight), "winding_consistent": bool(mesh.is_winding_consistent),
               "parts": int(len(parts)), "edges_head": edge_stats(L)}
        for side in ("left", "right"):
            inside = pinna_region(V, side)
            both = inside[E[:, 0]] & inside[E[:, 1]]
            row[f"edges_{side}_pinna"] = edge_stats(L[both])
            row[f"vertices_{side}_pinna"] = int(inside.sum())
        inventory[path.stem] = row
        print(f"{path.stem}: {row['vertices']:7d} v, extents {np.ptp(V, 0).round(3).tolist()} m, "
              f"pinna edge median {row['edges_left_pinna'].get('median_mm', float('nan')):.2f}/"
              f"{row['edges_right_pinna'].get('median_mm', float('nan')):.2f} mm, parts {row['parts']}, "
              f"watertight {row['watertight']}", flush=True)
    out = DERIVED_DIR / "hutubs" / "inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(inventory, indent=1))
    record("scripts/data/01_unpack_hutubs.py", {"archive": {"path": "raw/hutubs/3D_head_meshes.zip",
                                                           "sha256": file_hash(archive)}},
           {"inventory": "derived/hutubs/inventory.json", "meshes": f"raw/hutubs/meshes ({len(inventory)} files)"})
    print(f"{len(inventory)} meshes; inventory written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
