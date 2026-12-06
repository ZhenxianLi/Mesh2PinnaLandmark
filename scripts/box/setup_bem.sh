#!/usr/bin/env bash
# One-time setup of a CPU machine for the boundary-element runs; rerunning is harmless. From the hutubs205
# folder of the clone:
#   bash scripts/box/setup_bem.sh
# Installs libopengl0 (pymeshlab loads its filters against it) and the Python packages of the acoustic scripts,
# builds NumCalc from the Mesh2HRTF repository at a fixed commit into P205_HOME/tools (default ~/p205/tools),
# checks it on a rigid sphere against the analytic solution, prepares the data (make data; a copy of the raw
# public data is used when RAW_SRC exists, as in setup.sh) and fetches and unpacks the HUTUBS HRIRs (1.36 GB).
# The log goes to P205_HOME/logs/setup_bem.log. Then, with P205_NUMCALC exported as printed at the end, run the
# phases of scripts/acoustic/jobs_bem.py in order (perturbation, study, solve, analyse), e.g.
#   python scripts/acoustic/jobs_bem.py solve --workers 8 > jobs_bem_solve.txt
#   python scripts/box/queue.py jobs_bem_solve.txt --slots $(( $(nproc) / 8 )) --threads 1
# The study phase needs the out-of-fold predictions of the delivered estimator in RUNS_DIR/assembly/oof.npz.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
P205_HOME=${P205_HOME:-$HOME/p205}
PY=${PY:-python3}
M2H_REPO=https://github.com/Any2HRTF/Mesh2HRTF.git
M2H_COMMIT=e45d0436a6fbeca3db13828cbae23ca109225be3     # Mesh2HRTF 1.3.0
TOOLS="$P205_HOME/tools"
mkdir -p "$P205_HOME/logs" "$TOOLS/bin"
exec > >(tee -a "$P205_HOME/logs/setup_bem.log") 2>&1
echo "== $(date -u +%FT%TZ) BEM setup on $(hostname): $(nproc) CPUs, $(free -g | awk '/Mem/ {print $2}') GB"
df -h "$HOME" | tail -1

if ! ldconfig -p | grep -q "libOpenGL.so.0" || ! command -v g++ > /dev/null || ! command -v make > /dev/null; then
  SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
  $SUDO apt-get update -q
  $SUDO apt-get install -y -q libopengl0 build-essential git
fi
$PY -m pip install -q "rtree>=1.3" numpy scipy trimesh matplotlib h5py pillow pytest fast_simplification \
  pymeshlab triangle networkx
$PY -m pip install -q -e "$HERE" --no-deps

SRC="$TOOLS/Mesh2HRTF"
NUMCALC="$SRC/mesh2hrtf/NumCalc/bin/NumCalc"
if [ ! -x "$NUMCALC" ] || [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$M2H_COMMIT" ]; then
  rm -rf "$SRC"
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin "$M2H_REPO"
  git -C "$SRC" fetch -q --depth 1 origin "$M2H_COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
  make -C "$SRC/mesh2hrtf/NumCalc/src" -j "$(nproc)" > "$P205_HOME/logs/numcalc_build.log" 2>&1
fi
ln -sf "$NUMCALC" "$TOOLS/bin/NumCalc"
export P205_NUMCALC="$NUMCALC"
"$NUMCALC" -h | head -3 || true
(cd "$HERE" && $PY -m pytest -q tests/test_acoustic_numcalc.py)

RAW="$P205_HOME/data/raw"
RAW_SRC=${RAW_SRC:-$(git -C "$HERE" rev-parse --show-toplevel)/20_public_data_p205/data/raw}
if [ -d "$RAW_SRC" ] && [ ! -f "$RAW/hutubs/3D_head_meshes.zip" ]; then
  mkdir -p "$RAW"
  cp -r "$RAW_SRC"/. "$RAW"/
  if ls "$RAW"/hutubs/3D_head_meshes.zip.part-* > /dev/null 2>&1; then
    cat "$RAW"/hutubs/3D_head_meshes.zip.part-* > "$RAW/hutubs/3D_head_meshes.zip"
    rm "$RAW"/hutubs/3D_head_meshes.zip.part-*
  fi
fi
make -C "$HERE" data PY="$PY"
$PY "$HERE/scripts/acoustic/fetch_hrirs.py"
(cd "$HERE" && $PY -m pytest -q tests/test_acoustic*.py)
echo "== $(date -u +%FT%TZ) BEM setup done; before the runs: export P205_NUMCALC=$NUMCALC"
