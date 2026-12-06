"""Numbers of the acoustic validation: what the remaining landmark error of the estimator changes in the HRTF.

    python scripts/acoustic/acoustic_study.py

Inputs: RUNS_DIR/acoustic/bem_results.npz (collect.py), study_ears.json (bem_prep.py --study), the meshes'
warp.json (bem_warp.py) and the HUTUBS SOFA files. All spectra cover the frequencies of the runs (3-15 kHz) on
the directions of pinna205.acoustic.grid; a distance is the spectral distance of pinna205.acoustic.spectra per
direction, summarised by its median over the directions, and an N1 shift the median over the frontal
median-plane directions with a notch in both spectra of the relative shift (pinna205.acoustic.results.compare).
Per study ear:
  error          mean landmark error of the out-of-fold prediction, and of its parts across and along the
                 contours (mm)
  change         warped mesh against base mesh, for the full error and for each part: distance (all
                 directions) and N1 shift
  floor          base mesh against the HUTUBS simulation of the same ear (simulated directions): what our
                 meshing and solver settings alone change
  measured       base mesh against the HUTUBS measurement of the same ear (measured directions)
  between        the HUTUBS HRTFs of the subject against those of every other included subject, same ear
                 (median over the subjects; simulated and measured separately)
References over all included subjects: distance between every pair of subjects, per ear side, simulated and
measured, and the N1 shift between pairs of simulated HRTFs. Summaries: median and range over the study ears;
across against along paired within ear. Writes RUNS_DIR/acoustic/study.json and table.tex.
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np

from pinna205 import folds, provenance
from pinna205.acoustic import results, sofa, spectra
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"
PARTS = ("full", "across", "along")


def summary(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def hutubs_levels(res: results.Results, kind: str) -> dict:
    """Level of every included ear on the directions of `kind`: {ear: (positions, levels)}."""
    out = {}
    for s in folds.subjects():
        h = sofa.load_hrirs(s, kind)
        pos, idx = res.grid.subset(kind)
        for side in ("left", "right"):
            out[f"{s}_{side}"] = (pos, spectra.ir_level(h.ear(side)[idx], h.fs, res.freqs))
    return out


def pair_distances(levels: dict, side: str) -> dict:
    """Median-over-directions distance of every pair of subjects, one ear side: {(a, b): dB}."""
    ears = [e for e in levels if e.endswith(f"_{side}")]
    return {(a, b): float(np.median(spectra.spectral_distance(levels[a][1], levels[b][1])))
            for a, b in itertools.combinations(ears, 2)}


def pair_notch_shifts(res: results.Results, levels: dict, side: str) -> list[float]:
    ears = [e for e in levels if e.endswith(f"_{side}")]
    pos = levels[ears[0]][0]
    where = {p: i for i, p in enumerate(pos)}
    mp = [where[p] for p in res.grid.median_plane() if p in where]
    n1 = {e: spectra.notches(res.freqs, levels[e][1][mp]) for e in ears}
    return [spectra.notch_shift(n1[a], n1[b])[0] for a, b in itertools.combinations(ears, 2)]


def own_distance(pairs: dict, ear: str) -> float:
    return float(np.median([d for (a, b), d in pairs.items() if ear in (a, b)]))


def part(row: dict, name: str, key: str = "sd_median_db") -> float:
    """A figure of the change of one warped variant of a study ear; NaN when that variant was not solved."""
    return row["change"].get(name, {}).get(key, float("nan"))


def table(rows, refs) -> str:
    def cell(x, fmt="{:.2f}"):
        return fmt.format(x) if x is not None and np.isfinite(x) else "--"
    lines = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
             " & quantile & error & \\multicolumn{3}{c}{spectral change (dB)} & N1 shift & floor & between \\\\",
             "ear & level & (mm) & full & across & along & (\\%) & (dB) & (dB) \\\\", "\\midrule"]
    for r in rows:
        lines.append(f"{r['ear'].replace('_', ', ')} & {r['quantile_level']:.2f} & {r['error_mm']:.2f} & "
                     + " & ".join(cell(part(r, p)) for p in PARTS)
                     + f" & {cell(100 * part(r, 'full', 'n1_shift'), '{:.1f}')} & "
                     f"{cell(r['floor']['sd_median_db'])} & {cell(r['between_simulated_db'])} \\\\")
    lines += ["\\midrule",
              f"pairs of subjects (simulated, median) & & & {cell(refs['between_simulated_db']['median'])} & & & "
              f"{cell(100 * refs['between_simulated_n1_shift']['median'], '{:.1f}')} & & \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    res = results.load()
    study = json.loads((OUT / "study_ears.json").read_text())
    collected = json.loads((OUT / "collect.json").read_text())
    sim, mea = hutubs_levels(res, "simulated"), hutubs_levels(res, "measured")
    pairs = {(kind, side): pair_distances(lv, side) for kind, lv in (("simulated", sim), ("measured", mea))
             for side in ("left", "right")}
    rows = []
    for entry in study["ears"]:
        ear = entry["ear"]
        if not res.has(ear, "base"):
            print(f"{ear}: base mesh not solved, skipped", flush=True)
            continue
        side = ear.rsplit("_", 1)[1]
        w = json.loads((OUT / "meshes" / ear / "warp.json").read_text())
        base = res.level(ear, "base")
        row = {"ear": ear, "quantile_level": entry["quantile_level"], "error_mm": w["error_mm"],
               "across_mm": w["across_mm"], "along_mm": w["along_mm"],
               "along_share_of_squared_error": w["along_share_of_squared_error"], "fidelity": w["fidelity_full"],
               "change": {p: results.compare(res.level(ear, p), base, res.freqs, res.grid)
                          for p in PARTS if res.has(ear, p)},
               "max_relative_error": max(collected[t]["max_relative_error"] for t in collected
                                         if t.startswith(f"{ear}__"))}
        pos, lv = sim[ear]
        row["floor"] = results.compare(base[pos], lv, res.freqs, res.grid, pos)
        pos, lv = mea[ear]
        row["measured"] = results.compare(base[pos], lv, res.freqs, res.grid, pos)
        row["between_simulated_db"] = own_distance(pairs[("simulated", side)], ear)
        row["between_measured_db"] = own_distance(pairs[("measured", side)], ear)
        row["across_over_along"] = part(row, "across") / part(row, "along")
        rows.append(row)
    refs = {f"between_{kind}_db": summary([d for (k, _), p in pairs.items() if k == kind for d in p.values()])
            for kind in ("simulated", "measured")}
    refs["between_simulated_n1_shift"] = summary(pair_notch_shifts(res, sim, "left")
                                                 + pair_notch_shifts(res, sim, "right"))
    doc = {"generated": provenance.now(), "code": provenance.code_version(), "study_ears": study,
           "frequencies_hz": [float(res.freqs[0]), float(res.freqs[-1]), float(res.freqs[1] - res.freqs[0])],
           "directions": {"all": len(res.grid), "measured": int((res.grid.measured >= 0).sum()),
                          "simulated": int((res.grid.simulated >= 0).sum()),
                          "median_plane": int(len(res.grid.median_plane()))},
           "rows": rows, "references": refs,
           "summary": {**{f"change_{p}_db": summary(part(r, p) for r in rows) for p in PARTS},
                       **{f"n1_shift_{p}": summary(part(r, p, "n1_shift") for r in rows) for p in PARTS},
                       "across_over_along": summary(r.get("across_over_along") for r in rows),
                       "floor_db": summary(r["floor"]["sd_median_db"] for r in rows),
                       "base_vs_measured_db": summary(r["measured"]["sd_median_db"] for r in rows),
                       "between_simulated_db": summary(r["between_simulated_db"] for r in rows)}}
    (OUT / "study.json").write_text(json.dumps(doc, indent=1))
    (OUT / "table.tex").write_text(table(rows, refs))
    for r in rows:
        print(f"{r['ear']:11s} error {r['error_mm']:.2f} mm | change full {part(r, 'full'):.2f}, across "
              f"{part(r, 'across'):.2f}, along {part(r, 'along'):.2f} dB, N1 {100 * part(r, 'full', 'n1_shift'):.1f} % "
              f"| floor {r['floor']['sd_median_db']:.2f} dB, measured {r['measured']['sd_median_db']:.2f} dB, "
              f"between {r['between_simulated_db']:.2f} dB", flush=True)
    s = doc["summary"]
    if s["change_full_db"]["n"]:
        print(f"change (full) median {s['change_full_db']['median']:.2f} dB over {s['change_full_db']['n']} ears; "
              f"pairs of subjects (simulated) median {refs['between_simulated_db']['median']:.2f} dB; "
              f"floor median {s['floor_db']['median']:.2f} dB")
    print(f"written {OUT / 'study.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
