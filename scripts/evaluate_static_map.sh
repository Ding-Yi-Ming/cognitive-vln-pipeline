#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
PREPARED=${PREPARED:-prepared}
OUT=${OUT:-runs}
SEED=${SEED:-173}
DEVICE=${DEVICE:-cuda}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
"$PYTHON" -m cognitive_vln.static_map select-pair --out "$OUT" --seed "$SEED"
for name in neobert edgecoder; do
    path="$OUT/seed_${SEED}/$name"
    "$PYTHON" -u -m cognitive_vln.static_map evaluate --prepared "$PREPARED" --checkpoint "$path/best_common.pt" \
      --result "$path/evaluation_test.json" --device "$DEVICE"
    "$PYTHON" -u -m cognitive_vln.static_map export --prepared "$PREPARED" --checkpoint "$path/best_common.pt" \
      --directory "$path/export" --device "$DEVICE"
done
"$PYTHON" -m cognitive_vln.static_map compare --out "$OUT" --seed "$SEED" --result "$OUT/comparison_${SEED}.md"
