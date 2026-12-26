#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
if [[ $1 != --worker ]]; then
  tag=$1
  kind=$2
  data=$(realpath -e "$3")
  [[ $tag =~ ^[a-z0-9_-]+$ && ( $kind == diagnosis || $kind == controls ) ]]
  session=navigation-research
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
  cp scripts/*.py scripts/keypoint_experiment.sh "$out/code"
  git rev-parse HEAD > "$out/revision.txt"
  echo "$CODEX_THREAD_ID" > "$out/codex-thread.txt"
  printf -v command '%q ' bash "$root/scripts/keypoint_experiment.sh" --worker "$out" "$kind" "$data"
  pid=$(tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$root" -n "$tag" "exec $command")
  echo "$pid" >"$out/trainer.pid"
  phase=diagnostics
  if [[ "$kind" == controls ]];then phase=controls;fi
  printf -v cmd '%q ' "$wake" --thread "$CODEX_THREAD_ID" --directory "$out" --progress-interval 3600 \
     --stage "runner.exit:$pid" --stage preflight.exit --stage "$phase.exit" --stage verify.exit \
     --description "ABC 归因实验 $tag。先读 runs/v3_research/PLAN.md 顶部。定时查一次，终态核对对照、实际监督和各组结果。只做用户授权的 ABC 以及 09，勿重复启动。诊断结果不得充当正式分数。不打包。"
  echo "exec $cmd >>wake.log 2>&1" > "$out/wake.sh"
  tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$out" -n "$tag-wake" 'exec bash wake.sh' > "$out/wake.pid"
  echo "$session:$tag PID $pid, $session:$tag-wake, $out"
  exit 0
fi
out=$2
kind=$3
data=$4
exec >> "$out/run.log" 2>&1
trap 'rc=$?;echo "$rc" > "$out/runner.tmp";mv "$out/runner.tmp" "$out/runner.exit"' EXIT
echo $$ > "$out/runner.pid"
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
else
  "$root/.model/bin/python" "$out/code/keypoint_controls.py" "$data" "$out"
fi
date -u
