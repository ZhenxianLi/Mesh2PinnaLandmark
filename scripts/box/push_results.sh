#!/usr/bin/env bash
# Push the small results of the runs (scripts/box/collect_results.sh) to the branch box-results of the
# repository, under 50_box_results/<host>/<label>/, so that they can be read wherever the repository can.
# With a directory DIR the files of DIR are pushed instead of the collected results.
# The push goes through a small repository of its own in P205_HOME/results_repo that holds only that branch;
# it uses the remote of the clone, which must have been made with a token allowed to write to the repository.
# Pushing the same label again replaces that snapshot; concurrent pushes wait for each other.
#   bash scripts/box/push_results.sh [LABEL [DIR]]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
LABEL=${1:-latest}
SRC=${2:-}
P205_HOME=${P205_HOME:-$HOME/p205}
URL=$(git -C "$HERE" remote get-url origin)
RES="$P205_HOME/results_repo"
mkdir -p "$P205_HOME"
exec 9> "$RES.lock"
flock 9
if [ -z "$SRC" ]; then
  ARCHIVE=$(bash "$HERE/scripts/box/collect_results.sh" | tail -1 | cut -d: -f1)
fi
if [ ! -d "$RES/.git" ]; then
  git init -q "$RES"
  git -C "$RES" remote add origin "$URL"
fi
git -C "$RES" remote set-url origin "$URL"        # a new token set on the clone is used here too
if git -C "$RES" fetch -q origin box-results 2>/dev/null; then
  git -C "$RES" checkout -q -B box-results FETCH_HEAD
elif ! git -C "$RES" rev-parse -q --verify box-results > /dev/null; then
  git -C "$RES" symbolic-ref HEAD refs/heads/box-results          # first push: a branch of its own
fi
DEST="$RES/50_box_results/$(hostname)/$LABEL"
rm -rf "$DEST"
mkdir -p "$DEST"
if [ -n "$SRC" ]; then
  cp -r "$SRC"/. "$DEST"/
else
  tar -xzf "$ARCHIVE" -C "$DEST"
  rm -f "$ARCHIVE"
fi
git -C "$RES" add -A 50_box_results
if git -C "$RES" diff --cached --quiet; then
  echo "box-results: nothing new for $LABEL"
  exit 0
fi
git -C "$RES" -c user.name="p205 box" -c user.email="box@localhost" commit -q \
  -m "results of $(hostname), $LABEL, $(date -u +%FT%TZ)"
git -C "$RES" push -q origin HEAD:box-results
echo "box-results: pushed $LABEL ($(du -sh "$DEST" | cut -f1))"
