#!/usr/bin/env bash
# Start in tmux. The environment provides the joint C8/Nav2 architecture
# and the Habitat simulator. No pretrained policy or map checkpoint is used.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=$(realpath -m "${1:?provide a new run directory}")
shift
mkdir -p "$out"
if [[ -e "$out/runner.pid" || -e "$out/data" ]];then
  echo "Use a fresh directory" >&2
  exit 1
fi
printf '%s\n' "$$" > "$out/runner.pid"
exec >>"$out/train.log" 2>&1
trap 'rc=$?;printf "%s\n" "$rc" > "$out/runner.exit.tmp";mv "$out/runner.exit.tmp" "$out/runner.exit"' EXIT
git rev-parse HEAD > "$out/revision.txt"
src=$(cat runs/map_point_policy_joint_c8/source.path)
nav=$(cat runs/static_map_spatial_c9/source.path)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$nav:$root/scripts:$root/artifacts/static-map-20261218/deps"
pool="$root/runs/v3_research/rxr-scratch-checks/en"
cd "$src"
date -u
# Recheck the raw English split each launch. The frozen tokens are reusable.
"$root/.sim/bin/python" "$root/scripts/rxr_fit_pool.py" audit "$pool"
if [[ ! -s "$pool/data/words/metadata.json" ]];then
  HF_MODULES_CACHE="$pool/hf_modules" "$root/artifacts/reconverted-export-20261220/training/text-env/bin/python" "$root/scripts/rxr_fit_pool.py" tokens "$pool"
fi
"$root/.model/bin/python" "$root/scripts/train_rxr_scratch.py" "$out" "$@"
date -u
