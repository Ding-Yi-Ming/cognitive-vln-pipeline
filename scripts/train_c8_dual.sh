#!/usr/bin/env bash
# Run additive R2R and RxR training in tmux. Supply a fresh directory under runs/.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=$(realpath -m "${1:?provide a new run directory}")
mkdir -p "$out"
if [[ -e "$out/started" || -e "$out/runner.pid" ]]; then
  echo "Experiment already exists" >&2
  exit 1
fi
printf '%s\n' "$$" > "$out/runner.pid"
exec >> "$out/train.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$out/runner.exit.tmp"; mv "$out/runner.exit.tmp" "$out/runner.exit"' EXIT
git rev-parse HEAD > "$out/revision.txt"
base="$root/runs/map_point_policy_joint_c8"
src=$(cat "$base/source.path")
nav=$(cat "$root/runs/static_map_spatial_c9/source.path")
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$nav:$root/scripts:$root/artifacts/static-map-20261218/deps"
date -u
cd "$src"
"$root/.model/bin/python" "$root/scripts/train_c8_dual.py" --out "$out"
date -u
