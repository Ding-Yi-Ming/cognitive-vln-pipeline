#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $1 != --worker ]]; then
  root=$(cd "$(dirname "$0")/.." && pwd)
  cd "$root"
  tag=$1
  kind=$2
  data=$(realpath -e "$3")
  [[ $tag =~ ^[a-z0-9_-]+$ && ( $kind == diagnosis || $kind == controls || $kind == intent || $kind == review ) ]]
  session=navigation-research
  if [[ "$kind" == review ]]; then
    data=("$root/runs/map_point_policy_r2r_iteration_08" "$root/runs/map_point_policy_r2r_iteration_09"
          "$root/runs/abc-ab08" "$data" "$root/runs/abc-c08")
    for task in "${data[@]}"; do
      test -f "$task/runner.pid"
    done
  fi
  wake="$HOME/.local/share/research-tools/codex_wake_on_result.py"
  "$wake" --thread "${CODEX_THREAD_ID:?missing conversation}" --probe
  tmux has-session -t "=$session" 2>/dev/null || tmux new-session -d -s "$session" -n work -c "$root"
  wins=$(tmux list-windows -t "$session" -F '#W')
  for w in "$tag" "$tag-wake";do
    if grep -Fxq "$w" <<<"$wins";then echo "Busy: $w" >&2;exit 1;fi
  done
  out="$root/runs/$tag"
  mkdir "$out"
  mkdir "$out/code"
  cp scripts/*.py scripts/keypoint_paths.cpp scripts/keypoint_experiment.sh "$out/code"
  git rev-parse HEAD > "$out/revision.txt"
  echo "$CODEX_THREAD_ID" > "$out/codex-thread.txt"
  # Bash reads more of its script after the child exits, potentially hours later.
  printf -v command '%q ' bash "$out/code/keypoint_experiment.sh" --worker "$root" "$out" "$kind" "${data[@]}"
  pid=$(tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$root" -n "$tag" "exec $command")
  echo "$pid" >"$out/trainer.pid"
  phase=diagnostics
  if [[ "$kind" == controls ]];then phase=controls;fi
  if [[ "$kind" == intent ]];then phase=intent;fi
  if [[ "$kind" == review ]];then phase=dependencies;fi
  printf -v cmd '%q ' "$wake" --thread "$CODEX_THREAD_ID" --directory "$out" --progress-interval 3600 \
     --stage "runner.exit:$pid" --stage preflight.exit --stage "$phase.exit" --stage verify.exit \
     --description "导航对照实验 $tag。先读 reports/navigation/研究问题与证据.md 的当前问答和 runs/v3_research/PLAN.md 顶部。定时查一次，终态核对各组结果与回放。有新证据就更新相关结论、影响范围和复查条件。用户要求 A/B、09 和规划记忆实验都完成后一起分析，不重复启动。真值诊断不得充当正式分数。不打包。"
  echo "exec $cmd >>wake.log 2>&1" > "$out/wake.sh"
  tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$out" -n "$tag-wake" 'exec bash wake.sh' > "$out/wake.pid"
  echo "$session:$tag PID $pid, $session:$tag-wake, $out"
  exit 0
fi
root=$2
out=$3
kind=$4
shift 4
data=$1
exec >> "$out/run.log" 2>&1
trap 'rc=$?;echo "$rc" > "$out/runner.tmp";mv "$out/runner.tmp" "$out/runner.exit"' EXIT
echo $$ > "$out/runner.pid"
cd "$root"
if [[ "$kind" == review ]]; then
  echo 0 > "$out/preflight.exit"
  python3 -u "$out/code/keypoint_joint_review.py" "$out" "$@"
  exit 0
fi
src=$(cat runs/map_point_policy_joint_c8/source.path)
nav=$(cat runs/static_map_spatial_c9/source.path)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$nav:$out/code:$root/artifacts/static-map-20261218/deps:$src"
cd "$src"
date -u
if [[ "$kind" == diagnosis ]]; then
  "$root/.model/bin/python" "$out/code/keypoint_diagnose.py" "$root/runs/map_point_policy_r2r_iteration_08" "$data" "$out"
elif [[ "$kind" == intent ]]; then
  "$root/.model/bin/python" "$out/code/keypoint_intent.py" "$data" "$out"
else
  "$root/.model/bin/python" "$out/code/keypoint_controls.py" "$data" "$out"
fi
date -u
