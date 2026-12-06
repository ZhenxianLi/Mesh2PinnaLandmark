"""Subject-level five-fold partition of the benchmark.

    python scripts/data/06_make_folds.py

The included subjects (all meshes minus derived/exclusions.json), sorted by number, are permuted with
numpy.random.default_rng(0); fold i holds every fifth subject of the permutation starting at position i. Both
ears of a subject are in the same fold. Writes folds/subject_folds.json, which is part of the repository.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from pinna205.config import DERIVED_DIR, REPO_ROOT
from pinna205.provenance import code_version, file_hash, now, record, write_repo_json
from pinna205.schema import SCHEMA

N_FOLDS = 5
SEED = 0


def main() -> int:
    inventory = json.loads((DERIVED_DIR / "hutubs" / "inventory.json").read_text())
    exclusions = json.loads((DERIVED_DIR / "exclusions.json").read_text())
    subjects = sorted((s for s in inventory if s not in exclusions["excluded"]), key=lambda s: int(s[2:]))
    perm = np.random.default_rng(SEED).permutation(len(subjects))
    fold = {subjects[k]: int(j % N_FOLDS) for j, k in enumerate(perm)}
    doc = {"about": "subject-level five-fold partition of the HUTUBS pinna landmark benchmark",
           "generated_by": "scripts/data/06_make_folds.py", "generated": now(), "code": code_version(),
           "schema": SCHEMA.name, "n_folds": N_FOLDS, "seed": SEED,
           "rule": "numpy.random.default_rng(seed).permutation over the included subjects sorted by number; "
                   "fold i = positions i, i + 5, i + 10, ...",
           "excluded": exclusions["excluded"],
           "sizes": [sum(v == f for v in fold.values()) for f in range(N_FOLDS)],
           "subjects": {s: fold[s] for s in subjects}}
    out = REPO_ROOT / "folds" / "subject_folds.json"
    write_repo_json(out, doc)
    record("scripts/data/06_make_folds.py", {"exclusions": file_hash(DERIVED_DIR / "exclusions.json")},
           {"folds": "folds/subject_folds.json"}, {"sizes": doc["sizes"], "subjects": len(subjects)})
    print(f"{len(subjects)} subjects in {N_FOLDS} folds of sizes {doc['sizes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
