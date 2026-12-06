#!/usr/bin/env bash
# One-time setup of a rented GPU machine; rerunning is harmless. Run it from the hutubs205 folder of the clone:
#   bash scripts/box/setup.sh
# The torch already installed on the machine is kept (it matches the machine's CUDA); without one, the default
# wheel is installed. When a copy of the raw public data exists (RAW_SRC, default: the folder
# 20_public_data_p205/data/raw of the enclosing repository), it is used; otherwise the first step of the data
# pipeline downloads the files. The log goes to P205_HOME/logs/setup.log (default ~/p205).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
P205_HOME=${P205_HOME:-$HOME/p205}
PY=${PY:-python3}
mkdir -p "$P205_HOME/logs"
exec > >(tee -a "$P205_HOME/logs/setup.log") 2>&1
echo "== $(date -u +%FT%TZ) setup on $(hostname): $(nproc) CPUs, $(free -g | awk '/Mem/ {print $2}') GB"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no GPU visible"
df -h "$HOME" | tail -1

if ! $PY -c "import torch" 2>/dev/null; then
  $PY -m pip install torch torchvision
fi
$PY -m pip install -q "rtree>=1.3" trimesh scipy matplotlib h5py pillow pytest fast_simplification timm torchvision
$PY -m pip install -q -e "$HERE" --no-deps
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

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
(cd "$HERE" && $PY -m pytest -q)
echo "== $(date -u +%FT%TZ) setup done"
