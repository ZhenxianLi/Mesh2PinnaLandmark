"""Numbers of the acoustic study (Section VI, Table IV and Fig. 6 of the paper) in one result file.

    python scripts/acoustic/make_bem_results.py [--acoustic DIR] [--preds PATH] [--reference-ears PATH]
        [--out PATH]

DIR (default RUNS_DIR/acoustic) is read, never written. Four groups of numbers:
  perturbation   perturbation.json (perturbation_study.py --analyse): spectral change per kind and size, the
                 across/along ratio paired within ear, size and seed, the remeshing floor per ear; plus, from
                 meshes/<ear>/perturbation_<ear>.json, how much of the landmark displacement the surface
                 receives (fidelity) and the number of median-plane directions with a notch.
  study_ears     study_ears.json and meshes/<ear>/warp.json: the ten ears, their out-of-fold error with its
                 across and along parts, and the share of the displacement the surface receives.
  study          study.json (acoustic_study.py), when it exists (null otherwise): the change of every warped
                 mesh against its base mesh, the floor against the HUTUBS simulation, the distance to the
                 measurement and the between-subject references.
  derived        the between-subject reference of the same solver: every pair of base solves of one side in
                 bem_results.npz (the FABIAN head and the repeated head pp88 excluded; with --reference-ears,
                 a JSON file with lists "left" and "right", only the ears listed there), the median over the
                 directions of their spectral distance and their N1 shift (pinna205.acoustic.spectra); per-ear
                 counts of the study against its floors; the per-direction N1 jumps of the ear with the largest
                 N1 shift; and the rank of the largest study-ear error among the out-of-fold errors of all ears
                 (--preds, default RUNS_DIR/assembly/oof.npz, which must be the file the study ears were chosen
                 from: its SHA-256 is checked against study_ears.json; the labels are the lifted labels of
                 `make data`).
Writes --out (default RUNS_DIR/analysis/bem.json); every input file is recorded with its SHA-256.

The archives of release v1 hold the inputs: with hutubs205-bem-v1 unpacked to B and hutubs205-oof-v1 to O,
    --acoustic B/acoustic --reference-ears B/paper/between_subject_reference_ears.json
    --preds O/runs/assembly/oof.npz
give the numbers of B/paper/bem.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from pinna205 import crop, io, metric, provenance, report
from pinna205.acoustic import spectra
from pinna205.config import RUNS_DIR

PARTS = ("full", "across", "along")
SIZES = ("0.5mm", "1mm", "2mm")
KINDS = ("along", "across")
EXCLUDED_HEADS = ("pp01", "pp88", "pp96")


class Inputs:
    """The files read, with their SHA-256, by path relative to the acoustic folder."""

    def __init__(self, root: Path) -> None:
        self.root, self.files = root, {}

    def record(self, path: Path, label: str | None = None) -> Path:
        try:
            key = label or path.relative_to(self.root).as_posix()
        except ValueError:
            key = report.rel_path(path)
        self.files[key] = {"sha256": provenance.file_hash(path)}
        return path

    def json(self, path: Path):
        return json.loads(self.record(path).read_text())


def rng(values) -> dict:
    v = [float(x) for x in values if x is not None]
    return {"n": len(v), "min": min(v), "max": max(v)} if v else {"n": 0}


def perturbation(acoustic: Path, inputs: Inputs) -> dict:
    p = inputs.json(acoustic / "perturbation.json")
    ears_doc = inputs.json(acoustic / "perturbation_ears.json")
    runs = p["runs"]
    fidelity, surface_rms, dirs = [], {s: [] for s in SIZES}, []
    for ear in p["ears"]:
        q = inputs.json(acoustic / "meshes" / ear / f"perturbation_{ear}.json")
        for name, v in q["variants"].items():
            fidelity.append(v["fidelity"])
            size = {"050": "0.5mm", "100": "1mm", "200": "2mm"}[name.split("_")[1]]
            surface_rms[size].append(v["surface_rms_at_landmarks_mm"])
    for v in runs.values():
        dirs.append(v["n1_directions"])
    n1_dirs_by_kind = {k: rng(v["n1_directions"] for t, v in runs.items() if f"__{k}_" in t) for k in KINDS}
    return {
        "ears": p["ears"], "seed": ears_doc["seed"], "n_runs": len(runs),
        "sizes_mm": [0.5, 1.0, 2.0], "seeds": 3, "correlation_length_mm": 5.0,
        "by_kind_and_size": p["by_kind_and_size"],
        "across_over_along": p["across_over_along"],
        "across_over_along_all": rng(x["median"] for x in p["across_over_along"].values()) | {
            "min": min(x["min"] for x in p["across_over_along"].values()),
            "max": max(x["max"] for x in p["across_over_along"].values())},
        "remesh_floor": {e: {k: v[k] for k in ("sd_median_db", "sd_p90_db", "n1_shift", "n1_directions")}
                         for e, v in p["remesh_floor"].items()},
        "fidelity": rng(fidelity),
        "surface_rms_at_landmarks_mm": {s: rng(v) for s, v in surface_rms.items()},
        "n1_directions": rng(dirs), "n1_directions_by_kind": n1_dirs_by_kind,
        "directions": next(iter(runs.values()))["directions"],
        "median_plane_directions": next(iter(runs.values()))["median_plane_directions"],
    }


def study_ears(acoustic: Path, inputs: Inputs) -> dict:
    s = inputs.json(acoustic / "study_ears.json")
    rows = []
    for e in s["ears"]:
        w = inputs.json(acoustic / "meshes" / e["ear"] / "warp.json")
        rows.append({"ear": e["ear"], "quantile_level": e["quantile_level"], "error_mm": w["error_mm"],
                     "across_mm": w["across_mm"], "along_mm": w["along_mm"],
                     "along_share_of_squared_error": w["along_share_of_squared_error"],
                     "fidelity_full": w["fidelity_full"],
                     "landmark_rms_mm": {k: w["variants"][k]["landmark_rms_mm"] for k in PARTS},
                     "max_shift_mm": {k: w["variants"][k]["max_shift_mm"] for k in PARTS},
                     "surface_rms_at_landmarks_mm": {k: w["variants"][k]["surface_rms_at_landmarks_mm"]
                                                     for k in PARTS},
                     "flipped_faces": {k: w["variants"][k]["flipped_faces"] for k in PARTS},
                     "replaces": e.get("replaces"), "quantile_mm": e.get("quantile_mm"),
                     "candidates_turned_over": len(e.get("candidates_with_faces_turned_over", []))})
    first = inputs.json(acoustic / "study_ears_first_selection.json")
    return {"rule": s["rule"], "replacement_rule": s.get("replacement_rule"), "preds_sha256": s["preds_sha256"],
            "rows": rows, "replaced": [r["ear"] for r in rows if r.get("replaces")],
            "first_selection": [e["ear"] for e in first["ears"]],
            "fidelity_full": rng(r["fidelity_full"] for r in rows),
            "error_mm": rng(r["error_mm"] for r in rows)}


def study(acoustic: Path, inputs: Inputs):
    path = acoustic / "study.json"
    if not path.exists():
        return None
    s = inputs.json(path)
    rows = {r["ear"]: r for r in s["rows"]}
    return {"generated": s.get("generated"), "frequencies_hz": s.get("frequencies_hz"),
            "directions": s.get("directions"), "rows": rows, "references": s["references"],
            "summary": s["summary"],
            "n1_directions": rng(r["change"][p]["n1_directions"] for r in s["rows"] for p in PARTS
                                 if p in r["change"])}


def own_between(acoustic: Path, inputs: Inputs, reference: dict | None):
    """Between-subject reference of the same solver: per side, every pair of base solves, the median over the
    directions of the spectral distance, and the N1 shift."""
    z = np.load(inputs.record(acoustic / "bem_results.npz"))
    freqs, az = z["frequencies_hz"], z["azimuth_deg"]
    mp = np.flatnonzero(np.abs(az) < 1e-6)
    base = {str(t).split("__")[0]: z["level__" + str(t)] for t in z["runs"] if str(t).endswith("__base")}
    base = {e: v for e, v in base.items() if e.split("_")[0] not in EXCLUDED_HEADS}
    if reference is not None:
        keep = set(reference["left"]) | set(reference["right"])
        missing = sorted(keep - set(base))
        if missing:
            raise ValueError(f"reference ears without a base solve in bem_results.npz: {missing}")
        base = {e: v for e, v in base.items() if e in keep}
    out, all_d, all_n1 = {}, [], []
    for side in ("left", "right"):
        ears = sorted(e for e in base if e.endswith("_" + side))
        pairs = list(itertools.combinations(ears, 2))
        d = [float(np.median(spectra.spectral_distance(base[a], base[b]))) for a, b in pairs]
        n1 = {e: spectra.notches(freqs, base[e][mp]) for e in ears}
        sh = [s for s, n in (spectra.notch_shift(n1[a], n1[b]) for a, b in pairs) if n > 0]
        out[side] = {"n_ears": len(ears), "n_pairs": len(d), "median_db": float(np.median(d)), "min_db": min(d),
                     "max_db": max(d), "n1_pairs": len(sh), "n1_median": float(np.median(sh))}
        all_d += d
        all_n1 += sh
    out["all"] = {"n_pairs": len(all_d), "median_db": float(np.median(all_d)), "min_db": min(all_d),
                  "max_db": max(all_d), "n1_pairs": len(all_n1), "n1_median": float(np.median(all_n1))}
    out["directions"] = {"all": int(len(az)), "median_plane": int(len(mp))}
    return out, z, mp, freqs


def study_counts(study_doc: dict, pert: dict, z, mp, freqs) -> dict:
    """Per-ear counts of the study against its references, and the N1 jumps of the N1 outlier."""
    rows = study_doc["rows"]
    full = {e: r["change"]["full"]["sd_median_db"] for e, r in rows.items() if "full" in r["change"]}
    floor = {e: r["floor"]["sd_median_db"] for e, r in rows.items()}
    remesh_hi = max(v["sd_median_db"] for v in pert["remesh_floor"].values())
    remesh_lo = min(v["sd_median_db"] for v in pert["remesh_floor"].values())
    out = {"above_floor": [e for e in full if full[e] > floor[e]],
           "below_floor": [e for e in full if full[e] <= floor[e]],
           "above_remesh_hi": [e for e in full if full[e] > remesh_hi],
           "below_remesh_hi": [e for e in full if full[e] <= remesh_hi],
           "above_remesh_lo": [e for e in full if full[e] > remesh_lo], "remesh_floor_hi_db": remesh_hi,
           "remesh_floor_lo_db": remesh_lo}
    ear = max(full, key=lambda e: rows[e]["change"]["full"]["n1_shift"])
    nb = spectra.notches(freqs, z[f"level__{ear}__base"][mp])
    nf = spectra.notches(freqs, z[f"level__{ear}__full"][mp])
    ok = np.isfinite(nb) & np.isfinite(nf)
    rel = np.abs(nf[ok] - nb[ok]) / nb[ok]
    jump = rel > 0.10
    lo = np.minimum(nb[ok][jump], nf[ok][jump])
    hi = np.maximum(nb[ok][jump], nf[ok][jump])
    out["n1_outlier"] = {"ear": ear, "directions_with_notch": int(ok.sum()), "jump_threshold": 0.10,
                         "jump_n": int(jump.sum()),
                         "jump_lo_khz": float(np.median(lo)) / 1000.0 if jump.any() else None,
                         "jump_hi_khz": float(np.median(hi)) / 1000.0 if jump.any() else None,
                         "across_shift": rows[ear]["change"]["across"]["n1_shift"]
                         if "across" in rows[ear]["change"] else None}
    return out


def all_ears(study_ears_doc: dict, preds: Path, inputs: Inputs) -> dict:
    """Rank of the largest study-ear error among the out-of-fold errors of all ears (as bem_prep.oof_errors)."""
    h = provenance.file_hash(preds)
    if h != study_ears_doc["preds_sha256"]:
        raise ValueError(f"{preds.name} differs from the file the study ears were chosen from")
    inputs.record(preds)
    d = io.load_preds(preds)
    names = list(d["names"])
    gts = np.stack([crop.mirror_points(io.load_label(e)) if e.endswith("_right") else io.load_label(e)
                    for e in names])
    err = dict(zip(names, map(float, metric.ear_errors(d["points"], gts))))
    rows = study_ears_doc["rows"]
    top = max(rows, key=lambda r: r["error_mm"])
    m = top["error_mm"]
    return {"n_ears": len(err), "study_max_ear": top["ear"], "study_max_mm": m,
            "n_above_study_max": sum(1 for v in err.values() if v > m),
            "share_below_study_max": sum(1 for v in err.values() if v < m) / len(err),
            "max_mm": max(err.values()), "max_ear": max(err, key=err.get),
            "top_decile_target_mm": top["quantile_mm"] if "quantile_mm" in top else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acoustic", type=Path, default=RUNS_DIR / "acoustic")
    ap.add_argument("--preds", type=Path, default=RUNS_DIR / "assembly" / "oof.npz")
    ap.add_argument("--reference-ears", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis" / "bem.json")
    a = ap.parse_args()
    acoustic = a.acoustic.resolve()
    inputs = Inputs(acoustic)
    reference = json.loads(inputs.record(a.reference_ears, "reference_ears").read_text()) \
        if a.reference_ears else None
    doc = {
        "schema": "fantini2024-205",
        "about": "Numbers of the acoustic validation (Section VI, Table IV, Fig. 6), collected from the acoustic run "
                 "folder; the study part is null until study.json exists.",
        "settings": {"frequencies_hz": [3000.0, 15000.0, 250.0], "notch_band_hz": [4500.0, 14000.0],
                     "notch_prominence_db": 10.0, "sector_deg": {"max_azimuth": 30.0, "elevation": [-45.0, 90.0]},
                     "fine_edge_mm": 2.0, "fine_radius_mm": 45.0, "coarse_edge_mm": 5.0,
                     "warp_sigma_mm": 2.5, "warp_fade_mm": [4.0, 12.0],
                     "source": "pinna205.acoustic.design, grid, spectra, warp, mesh (fixed before the solves)"},
        "perturbation": perturbation(acoustic, inputs),
        "study_ears": study_ears(acoustic, inputs),
        "study": study(acoustic, inputs),
        "derived": None,
    }
    ob, z, mp, freqs = own_between(acoustic, inputs, reference)
    derived = {"own_between": ob}
    if doc["study"]:
        derived["study_counts"] = study_counts(doc["study"], doc["perturbation"], z, mp, freqs)
    derived["all_ears"] = all_ears(doc["study_ears"], a.preds, inputs)
    doc["derived"] = derived
    doc["provenance"] = {"script": "scripts/acoustic/make_bem_results.py", "command": report.command_line(),
                         "acoustic_dir": report.rel_path(acoustic) + " (input paths below are relative to it)",
                         "inputs": inputs.files, "code": provenance.code_version(), "time": provenance.now()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    n = len(doc["study_ears"]["rows"])
    print(f"written {report.rel_path(a.out)}: perturbation {doc['perturbation']['n_runs']} runs, {n} study ears, "
          f"study {'present' if doc['study'] else 'absent'}, {ob['all']['n_pairs']} between-subject pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
