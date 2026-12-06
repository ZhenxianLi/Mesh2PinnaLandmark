"""Statistics of the data for the paper (Section III): lifting residual, edge lengths, label spacing, crop sizes.

    python scripts/analysis/data_stats.py [--out RUNS_DIR/analysis/data_stats.json]

Reads DERIVED_DIR/landmarks/lift_report.json (scripts/data/03_lift_landmarks.py), DERIVED_DIR/hutubs/
inventory.json (scripts/data/01_unpack_hutubs.py), DERIVED_DIR/inventory.json (scripts/data/07_inventory.py)
and the ear cache (vertices per crop), for the included subjects only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, report
from pinna205.config import DERIVED_DIR, RUNS_DIR
from pinna205.earset import EarSet
from pinna205.schema import SCHEMA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "data_stats.json")
    a = ap.parse_args()
    inputs = {"lift_report": DERIVED_DIR / "landmarks" / "lift_report.json",
              "hutubs_inventory": DERIVED_DIR / "hutubs" / "inventory.json",
              "inventory": DERIVED_DIR / "inventory.json"}
    lift = json.loads(inputs["lift_report"].read_text())
    hut = json.loads(inputs["hutubs_inventory"].read_text())
    inv = json.loads(inputs["inventory"].read_text())
    subjects = folds.subjects()
    edges = {f"{s}_{side}": hut[s][f"edges_{side}_pinna"]["median_mm"] for s in subjects for side in ("left", "right")}
    heads = {s: hut[s]["edges_head"]["median_mm"] for s in subjects}
    es = EarSet()
    verts = {e.ear: int(len(e.vertices)) for e in es}
    spacing = {c: inv["spacing_2d"][c]["cv_median"] for c in inv["spacing_2d"]}
    doc = {"schema": SCHEMA.name, "about": __doc__.splitlines()[0], "subjects": len(subjects), "ears": len(verts),
           "lifting_residual": {"median_mm": lift["overall"]["median_mm"], "p95_mm": lift["overall"]["p95_mm"],
                                "max_mm": lift["overall"]["max_mm"],
                                "share_over_1mm_pct": 100.0 * lift["overall"]["share_over_1mm"],
                                "definition": lift["definition"]},
           "pinna_edge_length_mm": {"min_of_medians": min(edges.values()), "max_of_medians": max(edges.values()),
                                    "median_of_medians": float(np.median(list(edges.values())))},
           "head_edge_length_mm": {"min_of_medians": min(heads.values()), "max_of_medians": max(heads.values())},
           "crop_vertices": {"min": min(verts.values()), "max": max(verts.values()),
                             "median": int(np.median(list(verts.values())))},
           "spacing_cv_2d": {"per_contour_median": spacing, "min": min(spacing.values()), "max": max(spacing.values()),
                             "split_half_r": {c: inv["spacing_2d"][c]["profile_split_half_r"] for c in inv["spacing_2d"]}},
           "provenance": report.provenance_record("scripts/analysis/data_stats.py", inputs)}
    report.write_json(a.out, doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("provenance", "about")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
