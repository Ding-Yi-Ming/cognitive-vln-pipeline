#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export STATIC_MAP_REVISION="${STATIC_MAP_REVISION:-$(git rev-parse HEAD)}"
exec "${PYTHON:-python}" -u -m cognitive_vln.static_map train --prepared "${PREPARED:-prepared}" --out "${OUT:-runs/static_map_navigation_c9}" --device "${DEVICE:-cuda}" "$@"
