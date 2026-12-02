#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Usage: scripts/run_persistent_pilot.sh OUTPUT_DIR [CONFIG]}
config=${2:-configs/persistent-pipeline.json}
sim=${VLN_SIM_PYTHON:-.sim/bin/python}
pipeline() {
    "$sim" -m cognitive_vln.cli pipeline --config "$config" "$@"
}
mkdir -p "$out"
pipeline inspect-env > "$out/environment.json"
pipeline build-map --output "$out/maps" --teacher mock --tasks 10
pipeline ablation --maps "$out/maps" --output "$out/qwen" --budgets 0,1,3,5,10 --budget-sweep
pipeline ablation --maps "$out/maps" --output "$out/rules" --budgets 0,1,3,5,10 --budget-sweep --scorer rules
pipeline validate-map "$out/maps/snapshot-10/map.json"
pipeline visualize-map "$out/maps/snapshot-01/map.json" --output "$out/map-01.png"
pipeline visualize-map "$out/maps/snapshot-10/map.json" --output "$out/map-10.png"
