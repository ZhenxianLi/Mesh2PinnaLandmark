"""Assemble the surface-line bundle (MODEL_DIR/surface) from merged members and a combination table.

    python scripts/surface/bundle_surface.py --table RUNS_DIR/surface/ensemble/table.npz [--members m1 m2 ...]
        [--final-weight 1] [--out MODEL_DIR/surface] [--fp32] [--allow-missing]

Every member contributes its five fold models and, when present, its model trained on all ears, which enters
the member mean with --final-weight. Averaged snapshot weights (merge_snapshots.py) are taken when they exist,
the last epoch otherwise. Weights are stored in float16 with the canonical reference of each model. The
combination (sources, weights per landmark, pooling) is the one fitted on all folds by
eval_surface_ensemble.py --table; its member list must match the bundle. config.json records the schema, and
pinna205.deep.ensemble.SurfaceEnsemble refuses a bundle of another schema. A member with a missing fold model
is refused unless --allow-missing (smoke tests), which is recorded as "complete": false.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, provenance
from pinna205.deep import registry
from pinna205.deep.ensemble import BUNDLE_DIR, PRIOR_SOURCE
from pinna205.deep.model import LandmarkDiffusionNet, load_checkpoint, save_checkpoint
from pinna205.schema import SCHEMA


def pick(directory: Path, tag: str) -> Path | None:
    for f in (directory / f"{tag}_avg.pt", directory / f"{tag}.pt"):
        if f.exists():
            return f
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", type=Path, default=registry.RUNS / "ensemble" / "table.npz")
    ap.add_argument("--members", nargs="+", default=None, help="default: the members of the table")
    ap.add_argument("--final-weight", type=float, default=1.0, help="weight of the model trained on all ears")
    ap.add_argument("--out", type=Path, default=BUNDLE_DIR)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()

    with np.load(a.table) as t:
        if str(t["schema"]) != SCHEMA.name:
            print(f"REFUSING: {a.table} is for schema {t['schema']}")
            return 1
        table = {k: t[k] for k in t.files}
    sources = [str(s) for s in table["sources"]]
    members = a.members or [s for s in sources if s != PRIOR_SOURCE]
    if sorted(members) != sorted(s for s in sources if s != PRIOR_SOURCE):
        print(f"REFUSING: the table combines {sources}, the bundle would hold {members}")
        return 1

    staged = a.out.with_name(a.out.name + ".part")
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    meta = {"schema": SCHEMA.name, "pooling": str(table["pooling"]), "p": float(table["p"]), "sources": sources,
            "final_weight": a.final_weight, "complete": True, "members": {},
            "code": provenance.code_version(), "created": provenance.now()}
    for name in members:
        d = registry.member_dir(name)
        info = json.loads((d / "member.json").read_text())
        cfg = registry.model_config(info["recipe"])
        merge = json.loads((d / "merge.json").read_text()) if (d / "merge.json").exists() else {}
        models = []
        tags = [f"fold{k}" for k in range(folds.n_folds())] + (["final"] if a.final_weight > 0 else [])
        for tag in tags:
            src = pick(d, tag)
            if src is None:
                if tag == "final":
                    continue
                if not a.allow_missing:
                    print(f"REFUSING: {name} has no {tag} model")
                    shutil.rmtree(staged)
                    return 1
                meta["complete"] = False
                continue
            ck = load_checkpoint(src)
            LandmarkDiffusionNet(cfg).load_state_dict(ck["state"])            # raises on a mismatch
            save_checkpoint(staged / name / f"{tag}.pt", ck["state"], ck.get("canon_ref"), half=not a.fp32)
            models.append({"file": f"{tag}.pt", "weight": a.final_weight if tag == "final" else 1.0,
                           "weights": ck.get("averaged") or f"last epoch ({ck.get('epoch')})",
                           "canonical_pose": ck.get("canon_ref") is not None})
        if not models:
            print(f"REFUSING: {name} has no model")
            shutil.rmtree(staged)
            return 1
        meta["members"][name] = {"family": info["family"], "recipe": info["recipe"], "models": models,
                                 "oof_ears": merge.get("ears")}
        print(f"  {name:<20} {info['family']:<8} {len(models)} models: "
              + ", ".join(f"{m['file']} ({m['weights']})" for m in models))

    weights = np.asarray(table["weights"], float)
    np.savez_compressed(staged / "tables.npz", sources=np.array(sources), families=table["families"],
                        weights=weights, errors=table["errors"], schema=SCHEMA.name)
    (staged / "config.json").write_text(json.dumps(meta, indent=1))
    if a.out.exists():
        shutil.rmtree(a.out)
    staged.rename(a.out)
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file()) / 1e6
    print(f"{len(members)} members, sources {sources}, pooling {meta['pooling']}, p {meta['p']:g}; "
          f"{size:.1f} MB -> {a.out}" + ("" if meta["complete"] else "  (INCOMPLETE: models missing)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
