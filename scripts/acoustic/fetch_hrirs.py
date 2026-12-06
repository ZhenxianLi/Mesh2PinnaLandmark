"""Download the HUTUBS HRIRs, unpack their SOFA files and check them.

    python scripts/acoustic/fetch_hrirs.py [--skip-download]

Runs scripts/data/00_download.py --with-hrirs (size and MD5 of the archive are checked; an archive already
complete is not fetched again), then writes the measured and the simulated HRIRs of every subject to
raw/hutubs/hrirs/<subject>_<kind>.sofa (subject pp01 ... pp96, kind measured or simulated). The archive also
holds spherical-harmonics coefficients and figures, which are not unpacked. Every file is then read with
pinna205.acoustic.sofa; derived/hutubs/hrirs.json records, per kind, the sampling rates, the numbers of
directions and samples, the radii, the receiver positions and whether all subjects share one grid of source
directions.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
import zlib

import numpy as np

from pinna205.acoustic import sofa
from pinna205.config import DERIVED_DIR, RAW_DIR, REPO_ROOT
from pinna205.provenance import file_hash, record

ARCHIVE = RAW_DIR / "hutubs" / "HRIRs.zip"
MEMBER = re.compile(r"(?:^|/)pp(\d+)_HRIRs_(measured|simulated)\.sofa$")


def crc32(path) -> int:
    c = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(block, c)
    return c


def unpack() -> dict:
    """SOFA members of the archive written to HRIR_DIR; a file with the size and CRC of its member is kept."""
    sofa.HRIR_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for info in z.infolist():
            m = MEMBER.search(info.filename)
            if not m:
                continue
            subject, kind = f"pp{int(m.group(1)):02d}", m.group(2)
            dest = sofa.sofa_path(subject, kind)
            if not (dest.exists() and dest.stat().st_size == info.file_size and crc32(dest) == info.CRC):
                tmp = dest.with_suffix(".part")
                with z.open(info) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.rename(dest)
            files[dest.name] = {"member": info.filename, "size": info.file_size, "crc32": f"{info.CRC:08x}"}
    return files


def summarize(sets: list[sofa.HRIRSet]) -> dict:
    ref = sets[0]
    same_grid = all(np.array_equal(s.azimuth, ref.azimuth) and np.array_equal(s.elevation, ref.elevation)
                    and np.array_equal(s.radius, ref.radius) for s in sets)
    return {"files": len(sets), "sampling_rates_hz": sorted({s.fs for s in sets}),
            "directions": sorted({s.n_directions for s in sets}), "samples": sorted({s.ir.shape[-1] for s in sets}),
            "radii_m": sorted({float(r) for s in sets for r in np.unique(s.radius.round(6))}),
            "receivers_m": sorted({tuple(np.round(s.receivers, 6).ravel().tolist()) for s in sets}),
            "same_grid_for_all_subjects": bool(same_grid),
            "elevation_range_deg": [float(min(s.elevation.min() for s in sets)),
                                    float(max(s.elevation.max() for s in sets))]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-download", action="store_true", help="use the archive already in raw/hutubs")
    a = ap.parse_args()
    if not a.skip_download:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "data" / "00_download.py"), "--with-hrirs"],
                       check=True)
    files = unpack()
    print(f"{len(files)} SOFA files in {sofa.HRIR_DIR}", flush=True)
    summary = {}
    for kind in sofa.KINDS:
        names = sorted({re.match(r"(pp\d+)_", n).group(1) for n in files if n.endswith(f"_{kind}.sofa")},
                       key=lambda s: int(s[2:]))
        sets = [sofa.load_hrirs(s, kind) for s in names]
        summary[kind] = {"subjects": names, **summarize(sets)}
        k = summary[kind]
        print(f"{kind}: {k['files']} files, fs {k['sampling_rates_hz']} Hz, {k['directions']} directions, "
              f"{k['samples']} samples, radius {k['radii_m']} m, one grid for all: {k['same_grid_for_all_subjects']}",
              flush=True)
    out = DERIVED_DIR / "hutubs" / "hrirs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"directory": "raw/hutubs/hrirs", "files": files, "summary": summary}, indent=1))
    manifest = json.loads((RAW_DIR / "MANIFEST.json").read_text())
    archive = manifest["files"].get("hutubs/HRIRs.zip", {}).get("sha256") or file_hash(ARCHIVE)
    record("scripts/acoustic/fetch_hrirs.py", {"archive": {"path": "raw/hutubs/HRIRs.zip", "sha256": archive}},
           {"sofa": f"raw/hutubs/hrirs ({len(files)} files)", "summary": "derived/hutubs/hrirs.json"})
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
