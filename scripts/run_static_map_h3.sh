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
stage regression "$PYTHON" -m pytest -q tests/test_static_map.py tests/test_official_training_map.py
if [[ -n ${H3_REFERENCE_RUNS:-} ]]; then
    # Second stage. Keep the original E1 gates, candidate files and disjoint masks.
    cache="$H3_REFERENCE_RUNS"
    test -s "$cache/frozen_protocol.json"
    test -s "$cache/E1/seed_173/neobert/best_common.pt"
    test ! "$cache" -ef "$OUT"
    cmp configs/static_map_h3/{a3_matched,a7_deep_region}.json
    matrix=()
    for model in A3_A7 A1 A4 A2_4 A2_8 A5_E1 A5_E4 A6 A8_deep A8_compact; do
        matrix+=("$model:173:neobert")
    done
    declare -A config=([A3_A7]=a3_matched [A1]=a1_no_global_loss [A4]=a4_no_member_sum
                       [A2_4]=a2_slots4 [A2_8]=a2_slots8 [A5_E1]=a5_baseline [A5_E4]=a5_no_features
                       [A6]=large_512 [A8_deep]=wide_deep [A8_compact]=wide_compact)
    summaries=(neobert strict)
else
    cache="$OUT"
    summaries=(neobert edgecoder)
    # This is the complete primary matrix, fixed before evaluating any held-out predictions.
    matrix=(E1:173:neobert E3:173:neobert E4:173:neobert E2:173:neobert E5:173:neobert)
    for seed in 271 389; do
        for model in E1 E3 E4; do matrix+=("$model:$seed:neobert"); done
    done
    matrix+=(E1:173:edgecoder E4:173:edgecoder)
    declare -A config=([E1]=e1_no_global [E3]=e3_global_readout [E4]=e4_global_feedback
                       [E2]=e2_simple_global [E5]=e5_no_refine)
    stage validate "${cli[@]}" validate-data --prepared "$PREPARED" --result "$OUT/data_contract_report.json"
    stage targets "${cli[@]}" prepare-targets --prepared "$PREPARED" --out "$OUT/targets"
    stage candidates "${cli[@]}" make-candidates --prepared "$PREPARED" --out "$OUT/candidates"
fi
freeze() {
    "$PYTHON" - "$OUT" "$cache" "${matrix[@]}" <<'PY'
import os,sys
from pathlib import Path
from cognitive_vln.static_map.common import dump,read
from cognitive_vln.static_map.config import read_config
root,cache=map(Path,sys.argv[1:3])
data=dict(revision=os.environ['STATIC_MAP_REVISION'],runs=sys.argv[3:],
          settings={p.stem:read_config(p) for p in Path('configs/static_map_h3').glob('*.json') if p.stem!='e0_legacy'},
          protocols={f'{folder}/{split}':read(cache/folder/f'{split}.json')['protocol_id']
                     for folder in ('candidates','targets') for split in ('train','val_unseen','test')})
if root!=cache:
    ref=read(cache/'frozen_protocol.json')
    if ref['protocols']!=data['protocols']:
        raise ValueError('The primary candidate and target protocols changed')
    data['reference_revision']=ref['revision']
file=root/'frozen_protocol.json'
if file.exists() and data!=read(file):
    raise ValueError('Different protocol already frozen')
dump(file,data)
PY
}
stage freeze freeze
for item in "${matrix[@]}"; do
    IFS=: read -r model seed name <<< "$item"
    base="$OUT"
    if [[ $model == A5_* ]]; then base="$OUT/strict"; fi
    path="$base/$model/seed_$seed/$name"
    label="${model}_${seed}_$name"
    extra=()
    if [[ -f "$path/last.pt" ]]; then extra+=(--resume); fi
    stage "train_$label" "${cli[@]}" train --prepared "$PREPARED" --out "$base/$model" --cache-root "$cache" \
        --config "configs/static_map_h3/${config[$model]}.json" --name "$name" --seed "$seed" \
        --device "$DEVICE" "${extra[@]}"
    common=(--prepared "$PREPARED" --checkpoint "$path/best_common.pt" --device "$DEVICE")
    controls=()
    if [[ $model == E1 && $seed == 173 ]]; then controls+=(--controls); fi
    stage "val_$label" "${cli[@]}" evaluate "${common[@]}" --cache-root "$cache" --split val_unseen --fusion \
        --result "$path/evaluation_val_unseen.json" "${controls[@]}"
    if [[ $seed == 173 && $name == neobert && $model =~ ^E[134]$ ]]; then
        stage "strict_$label" "${cli[@]}" evaluate "${common[@]}" --cache-root "$cache" --split val_unseen \
            --mask-protocol strict_semantic_mask_v1 --result "$path/strict_val.json"
    fi
    stage "diagnostic_$label" "${cli[@]}" evaluate "${common[@]}" --cache-root "$cache" --split train --result "$path/evaluation_train.json"
    stage "test_$label" "${cli[@]}" evaluate "${common[@]}" --cache-root "$cache" --split test --fusion \
        --result "$path/evaluation_test.json" "${controls[@]}"
    stage "export_$label" "${cli[@]}" export "${common[@]}" --directory "$path/export"
done
for group in "${summaries[@]}"; do
    base="$OUT"
    name="$group"
    if [[ $group == strict ]]; then
        base="$OUT/strict"
        name=neobert
    fi
    for split in val_unseen test; do
        prefix="$OUT/summary_${group}_$split"
        stage "summary_${group}_$split" "${cli[@]}" summarize-h3 --runs "$base" --name "$name" --split "$split" \
            --result "$prefix.md" --table "$prefix.csv"
    done
done
if [[ -n ${DELIVERY:-} ]]; then
    stage pack "$PYTHON" scripts/pack_static_map.py --runs "$OUT" --output "$DELIVERY"
fi
