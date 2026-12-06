#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" != 5 || "$1" != -u || "$2" != -m || "$3" != cognitive_vln.model_worker || "$4" != instance-label ]]; then
    echo "Expected a discovery worker process" >&2
    exit 2
fi
exec "${CVLN_DISCOVERY_PYTHON:?Missing model Python path}" -u -m scripts.qwen_discovery_worker "$4" "$5"
