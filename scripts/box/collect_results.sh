#!/usr/bin/env bash
# Pack the small results of the runs (JSON, out-of-fold predictions, combination tables, logs, the delivered
# assembly table) into one archive for transfer: P205_HOME/box_results_<UTC time>.tgz. Weights, caches, view
# renders and snapshot predictions stay on the machine. Rerun at any time; every call writes a new archive.
#   bash scripts/box/collect_results.sh
set -euo pipefail
PY=${PY:-python3}
RUNS=$($PY -c 'from pinna205.config import RUNS_DIR; print(RUNS_DIR)')
MODEL=$($PY -c 'from pinna205.config import MODEL_DIR; print(MODEL_DIR)')
CACHE=$($PY -c 'from pinna205.config import CACHE_DIR; print(CACHE_DIR)')
OUT=${P205_HOME:-$HOME/p205}/box_results_$(date -u +%Y%m%dT%H%MZ).tgz
LIST=$(mktemp)
(cd "$RUNS" && find . \( -name '*.json' -o -name '*.txt' -o -name '*.log' -o -name 'oof*.npz' \
    -o -name 'fold*.npz' -o -name 'table*.npz' -o -name 'combiner.npz' -o -path './baselines/*.npz' \) \
    -not -path '*smoke*' -not -path '*/snapshots/*' -size -20M | sed "s|^\.|runs|") > "$LIST"
[ -f "$CACHE/oof_prior.npz" ] && echo "cache/oof_prior.npz" >> "$LIST"
[ -f "$CACHE/oof_prior_repaired.npz" ] && echo "cache/oof_prior_repaired.npz" >> "$LIST"
[ -f "$MODEL/assembly.npz" ] && echo "model/assembly.npz" >> "$LIST"
STAGE=$(mktemp -d)
ln -s "$RUNS" "$STAGE/runs"
ln -s "$CACHE" "$STAGE/cache"
ln -s "$MODEL" "$STAGE/model"
tar -czhf "$OUT" -C "$STAGE" -T "$LIST"
rm -rf "$STAGE" "$LIST"
echo "$OUT: $(du -h "$OUT" | cut -f1)"
