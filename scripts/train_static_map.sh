#!/usr/bin/env bash
# Run inside tmux after downloading both pinned checkpoints.
set -euo pipefail
umask 077
OUT=$(realpath -m "${1:?experiment directory}")
MAPS=$(realpath "${2:?converted MP3D root}")
ZIP=$(realpath -m "${3:?output ZIP path}")
PYTHON=${PYTHON:-.model/bin/python}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$OUT/deps:$PWD" HF_HUB_OFFLINE=1
# Only SwiGLU is imported from xFormers. Both text models use unpacked input.
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
echo "$$" > "$OUT/run.pid"
revision=$(git rev-parse HEAD)
if [[ -f "$OUT/revision.txt" && "$(<"$OUT/revision.txt")" != "$revision" ]]; then
    echo "Revision changed; use a new output directory." >&2
    exit 1
fi
echo "$revision" > "$OUT/revision.txt"
export STATIC_MAP_REVISION="$revision"

stage() {
    local tag=$1
    shift
    local marker="$OUT/$tag.exit"
    if ! git diff --quiet "$revision" -- cognitive_vln/static_map scripts/train_static_map.sh; then
        echo "Static encoder source changed during run." > "$OUT/$tag.log"
        echo 1 > "$marker"
        return 1
    fi
    if [[ -f "$marker" && "$(<"$marker")" == 0 ]]; then
        return
    fi
    echo "$(date -u +%FT%TZ) $tag" | tee -a "$OUT/stages.log"
    local status attempt free
    for attempt in 1 2 3; do
        if [[ "$1" =~ ^(cache|train|test|export)$ ]]; then
            while true; do
                free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
                if (( free >= 6144 )); then
                    break
                fi
                echo "$(date -u +%FT%TZ) $tag waiting for GPU memory ($free MiB free)" >> "$OUT/stages.log"
                sleep 30
            done
        fi
        status=0
        "$PYTHON" -u -m cognitive_vln.static_map "$@" --out "$OUT" > "$OUT/$tag.log" 2>&1 || status=$?
        if (( status == 0 || attempt == 3 )) || ! grep -q 'CUDA out of memory' "$OUT/$tag.log"; then
            break
        fi
        mv "$OUT/$tag.log" "$OUT/$tag.attempt-$attempt.log"
        echo "$(date -u +%FT%TZ) $tag CUDA OOM on attempt $attempt" >> "$OUT/stages.log"
        sleep 30
    done
    echo "$status" > "$marker.tmp"
    mv "$marker.tmp" "$marker"
    return "$status"
}
stage audit audit --maps "$MAPS"
stage cache cache
for op in train test export; do
    for name in neobert edgecoder; do
        stage "${op}_$name" "$op" --name "$name"
    done
done
stage report report
stage archive archive --archive "$ZIP"
