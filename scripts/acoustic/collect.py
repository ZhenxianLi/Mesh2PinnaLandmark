"""Gather the finished runs of the solver into one file.

    python scripts/acoustic/collect.py

Reads every run of RUNS_DIR/acoustic/bem/ that has run.json (bem_run.py) and writes
RUNS_DIR/acoustic/bem_results.npz: the frequencies, the grid (angles, radius, indices in the HUTUBS grids) and,
per run <ear>__<variant>, the complex pressure (grid points, frequencies), the HRTF level in dB relative to the
free-field point source of the run's own source element (pinna205.acoustic.spectra.bem_level; a warped variant
has its own element area), and the relative error and iterations of every step. RUNS_DIR/acoustic/collect.json
lists, per run, the steps, the largest relative error, the steps that did not converge and the CPU hours.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from pinna205.acoustic import grid, numcalc, spectra
from pinna205.config import RUNS_DIR

OUT = RUNS_DIR / "acoustic"


def main() -> int:
    runs = sorted(p.parent for p in (OUT / "bem").glob("*/run.json"))
    if not runs:
        print(f"no finished run in {OUT / 'bem'}")
        return 1
    out, summary, freqs, g = {}, {}, None, None
    for root in runs:
        tag = root.name
        res = numcalc.read_results(root)
        rg = grid.EvalGrid.load(root / "grid.json")
        if freqs is None:
            freqs, g = res["frequencies_hz"], rg
        if not np.array_equal(res["frequencies_hz"], freqs) or not np.array_equal(rg.azimuth, g.azimuth) \
                or not np.array_equal(rg.elevation, g.elevation):
            raise ValueError(f"{tag}: frequencies or grid differ from those of {runs[0].name}")
        meta = res["meta"]
        out[f"pressure__{tag}"] = res["pressure"]
        out[f"level__{tag}"] = spectra.bem_level(res["pressure"], freqs, res["source_area_m2"], g.radius,
                                                 rho=meta["density_kg_m3"], velocity=meta["source_velocity_m_s"])
        out[f"relative_error__{tag}"] = np.array([log["relative_error"] for log in res["logs"]])
        out[f"iterations__{tag}"] = np.array([log["iterations"] for log in res["logs"]])
        run = json.loads((root / "run.json").read_text())
        summary[tag] = {"steps": run["steps"], "max_relative_error": run["max_relative_error"],
                        "not_converged": run["not_converged"], "cpu_hours": run["cpu_hours"],
                        "elements": meta["elements"], "source_area_mm2": res["source_area_m2"] * 1e6}
    np.savez_compressed(OUT / "bem_results.npz", frequencies_hz=freqs, azimuth_deg=g.azimuth,
                        elevation_deg=g.elevation, radius_m=g.radius, measured_index=g.measured,
                        simulated_index=g.simulated, runs=np.array(sorted(summary)), **out)
    (OUT / "collect.json").write_text(json.dumps(summary, indent=1))
    hours = sum(s["cpu_hours"] for s in summary.values())
    bad = [t for t, s in summary.items() if s["not_converged"]]
    print(f"{len(summary)} runs, {hours:.1f} CPU hours; not converged: {bad or 'none'}; written "
          f"{OUT / 'bem_results.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
