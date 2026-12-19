#!/usr/bin/env bash
# Training and validation ONLY. Held-out test and export are separate explicit steps.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
PREPARED=${PREPARED:-prepared}
OUT=${OUT:-runs}
CONFIG=${CONFIG:-configs/static_map.json}
SEED=${SEED:-173}
DEVICE=${DEVICE:-cuda}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir -p "$OUT/logs"
extra=()
if [[ ${RESUME:-0} == 1 ]]; then extra+=(--resume); fi
for name in neobert edgecoder; do
    "$PYTHON" -u -m cognitive_vln.static_map train --prepared "$PREPARED" --out "$OUT" \
      --config "$CONFIG" --name "$name" --seed "$SEED" --device "$DEVICE" \
      "${extra[@]}" 2>&1 | tee -a "$OUT/logs/${name}_${SEED}.log"
done
