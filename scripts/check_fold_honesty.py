"""Check that the out-of-fold results on disk were produced without the labels of their own fold.

    python scripts/check_fold_honesty.py [--runs RUNS_DIR] [--include-smoke]

1. Every prediction file under the runs directory (an npz written by pinna205.io.save_preds) records, per ear,
   the ear's own fold (out-of-fold) or -1 (a model trained on all folds); io.load_preds refuses anything else.
2. A results file that lists the training ears of a fold model holds no ear of that fold; one that counts them
   holds at most the training ears of the fold and exactly its test ears.
3. The fusion tables of scripts/assembly/eval_assembly.py are fitted again inside folds.guard(k), from the
   training folds only, and compared with the recorded ones.
The guard of pinna205.folds already makes the estimation code raise on a held-out label; these checks look at
what was written. Directories named smoke are skipped unless --include-smoke.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import folds, fusion, io
from pinna205.config import RUNS_DIR
from pinna205.earset import EarSet

PRED_KEYS = {"names", "points", "fold", "frame", "schema"}


def prediction_files(root: Path, smoke: bool) -> list[Path]:
    out = []
    for f in sorted(root.rglob("*.npz")):
        if not smoke and "smoke" in f.relative_to(root).parts:
            continue
        with np.load(f) as z:
            if PRED_KEYS <= set(z.files):
                out.append(f)
    return out


def check_predictions(files) -> list[str]:
    bad = []
    for f in files:
        try:
            with np.load(f) as z:
                frame = str(z["frame"])
            io.load_preds(f, frame=frame)
        except ValueError as exc:
            bad.append(f"{f}: {exc}")
    return bad


def check_results(root: Path, smoke: bool) -> tuple[int, list[str]]:
    bad, n = [], 0
    for f in sorted(root.rglob("*.json")):
        if not smoke and "smoke" in f.relative_to(root).parts:
            continue
        try:
            doc = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        entries = [(doc.get("fold"), doc.get("train_ears"), doc.get("test_ears"))]
        if isinstance(doc.get("folds"), dict):
            entries += [(int(k), v.get("train_ears"), v.get("test_ears")) for k, v in doc["folds"].items()
                        if isinstance(v, dict) and str(k).lstrip("-").isdigit()]
        if isinstance(doc.get("per_fold"), list):
            entries += [(v.get("fold"), v.get("train_ears"), v.get("test_ears")) for v in doc["per_fold"]
                        if isinstance(v, dict)]
        if doc.get("limit"):
            continue                     # a run restricted to a few ears per fold
        for k, train, test in entries:
            if not isinstance(k, int) or k < 0:
                continue
            tr, te = folds.split(k)
            if isinstance(train, list):
                n += 1
                leak = [e for e in train if folds.fold_of_ear(e) == k]
                if leak:
                    bad.append(f"{f}: fold {k} trained on {len(leak)} ears of fold {k} (first {leak[0]})")
            elif isinstance(train, int) and isinstance(test, int):
                n += 1
                if train > len(tr) or test != len(te):
                    bad.append(f"{f}: fold {k} has {train} training / {test} test ears, the split has "
                               f"{len(tr)} / {len(te)}")
    return n, bad


def check_assembly(root: Path, smoke: bool) -> tuple[int, list[str]]:
    bad, n = [], 0
    for f in sorted(root.rglob("assembly.json")):
        if not smoke and "smoke" in f.relative_to(root).parts:
            continue
        doc = json.loads(f.read_text())
        zs, zi = io.load_preds(doc["inputs"]["surface"]), io.load_preds(doc["inputs"]["image"])
        surf, img = dict(zip(zs["names"], zs["points"])), dict(zip(zi["names"], zi["points"]))
        names = doc["ears"]
        S, I = np.stack([surf[e] for e in names]), np.stack([img[e] for e in names])
        es = EarSet(ears=names)
        fold = np.array([folds.fold_of_ear(e) for e in names])
        for mode, per_fold in doc["folds"].items():
            for k, rec in per_fold.items():
                k = int(k)
                with folds.guard(k):
                    tr = fold != k
                    G = es.landmarks(np.flatnonzero(tr))
                    t = fusion.fit(S[tr], I[tr], G, scalar=mode == "scalar")
                n += 1
                if not (np.allclose(t.wt, rec["wt"]) and np.allclose(t.wb, rec["wb"])):
                    bad.append(f"{f}: the {mode} table of fold {k} is not the one fitted on the training folds")
    return n, bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=RUNS_DIR)
    ap.add_argument("--include-smoke", action="store_true")
    a = ap.parse_args()
    files = prediction_files(a.runs, a.include_smoke)
    bad = check_predictions(files)
    n_res, bad_res = check_results(a.runs, a.include_smoke)
    n_asm, bad_asm = check_assembly(a.runs, a.include_smoke)
    print(f"{len(files)} prediction files, {n_res} fold models in results files, {n_asm} fusion tables checked")
    for b in bad + bad_res + bad_asm:
        print("FAIL", b)
    print("fold honesty: no problem found" if not (bad or bad_res or bad_asm) else "fold honesty: FAILED")
    return 1 if bad or bad_res or bad_asm else 0


if __name__ == "__main__":
    sys.exit(main())
