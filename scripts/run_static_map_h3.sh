#!/usr/bin/env bash
# Run from the frozen source tree. One GPU, one training process at a time.
set -euo pipefail
umask 077
: "${OUT:?}" "${PREPARED:?}" "${STATIC_MAP_REVISION:?}"
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
STATUS=${STATUS:-"$OUT/status"}
mkdir -p "$STATUS" "$OUT/logs"
echo $$ > "$STATUS/run.pid"
cli=("$PYTHON" -u -m cognitive_vln.static_map)
current=pipeline
mark() {
    printf '%s\n' "$2" > "$STATUS/$1.exit.tmp"
    mv "$STATUS/$1.exit.tmp" "$STATUS/$1.exit"
}
finish() {
    local rc=$?
    if [[ $current != pipeline && $rc != 0 ]]; then mark "$current" "$rc"; fi
    mark pipeline "$rc"
    echo "$(date -u +%FT%TZ) $current $rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
stage() {
    local key=$1
    shift
    if [[ -f "$STATUS/$key.exit" && $(<"$STATUS/$key.exit") == 0 ]]; then return; fi
    current=$key
    echo "$(date -u +%FT%TZ) $key" | tee -a "$STATUS/stages.log"
    "$@" 2>&1 | tee -a "$OUT/logs/$key.log"
    mark "$key" 0
    current=pipeline
}
# This is the complete primary matrix, fixed before evaluating any held-out predictions.
matrix=(E1:173:neobert E3:173:neobert E4:173:neobert E2:173:neobert E5:173:neobert)
for seed in 271 389; do
    for model in E1 E3 E4; do matrix+=("$model:$seed:neobert"); done
done
matrix+=(E1:173:edgecoder E4:173:edgecoder)
declare -A config=([E1]=e1_no_global [E3]=e3_global_readout [E4]=e4_global_feedback
                   [E2]=e2_simple_global [E5]=e5_no_refine)
stage regression "$PYTHON" -m pytest -q tests/test_static_map.py tests/test_official_training_map.py
stage validate "${cli[@]}" validate-data --prepared "$PREPARED" --result "$OUT/data_contract_report.json"
stage targets "${cli[@]}" prepare-targets --prepared "$PREPARED" --out "$OUT/targets"
stage candidates "${cli[@]}" make-candidates --prepared "$PREPARED" --out "$OUT/candidates"
freeze() {
    "$PYTHON" - "$OUT" "${matrix[@]}" <<'PY'
import os,sys
from pathlib import Path
from cognitive_vln.static_map.common import dump,read
from cognitive_vln.static_map.config import read_config
root=Path(sys.argv[1])
data=dict(revision=os.environ['STATIC_MAP_REVISION'],runs=sys.argv[2:],
          settings={p.stem:read_config(p) for p in Path('configs/static_map_h3').glob('e[1-5]*.json')},
          protocols={f'{folder}/{split}':read(root/folder/f'{split}.json')['protocol_id']
                     for folder in ('candidates','targets') for split in ('train','val_unseen','test')})
file=root/'frozen_protocol.json'
if file.exists() and data!=read(file):
    raise ValueError('Different protocol already frozen')
dump(file,data)
PY
}
stage freeze freeze
for item in "${matrix[@]}"; do
    IFS=: read -r model seed name <<< "$item"
    path="$OUT/$model/seed_$seed/$name"
    label="${model}_${seed}_$name"
    extra=()
    if [[ -f "$path/last.pt" ]]; then extra+=(--resume); fi
    stage "train_$label" "${cli[@]}" train --prepared "$PREPARED" --out "$OUT/$model" \
        --config "configs/static_map_h3/${config[$model]}.json" --name "$name" --seed "$seed" \
        --device "$DEVICE" "${extra[@]}"
    common=(--prepared "$PREPARED" --checkpoint "$path/best_common.pt" --device "$DEVICE")
    controls=()
    if [[ $model == E1 && $seed == 173 ]]; then controls+=(--controls); fi
    stage "val_$label" "${cli[@]}" evaluate "${common[@]}" --split val_unseen --fusion \
        --result "$path/evaluation_val_unseen.json" "${controls[@]}"
    if [[ $seed == 173 && $name == neobert && $model != E2 && $model != E5 ]]; then
        stage "strict_$label" "${cli[@]}" evaluate "${common[@]}" --split val_unseen \
            --mask-protocol strict_semantic_mask_v1 --result "$path/strict_val.json"
    fi
    stage "diagnostic_$label" "${cli[@]}" evaluate "${common[@]}" --split train --result "$path/evaluation_train.json"
    stage "test_$label" "${cli[@]}" evaluate "${common[@]}" --split test --fusion \
        --result "$path/evaluation_test.json" "${controls[@]}"
    stage "export_$label" "${cli[@]}" export "${common[@]}" --directory "$path/export"
done
for name in neobert edgecoder; do
    for split in val_unseen test; do
        prefix="$OUT/summary_${name}_$split"
        stage "summary_${name}_$split" "${cli[@]}" summarize-h3 --runs "$OUT" --name "$name" --split "$split" \
            --result "$prefix.md" --table "$prefix.csv"
    done
done
if [[ -n ${DELIVERY:-} ]]; then
    stage pack "$PYTHON" scripts/pack_static_map.py --runs "$OUT" --output "$DELIVERY"
fi
