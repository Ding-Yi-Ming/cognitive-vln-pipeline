#!/usr/bin/env bash
set -euo pipefail
umask 077
# Always attach training to its own persistent windows and the originating dialog.
if [[ ${1:-} != --worker ]]; then
  root=$(cd "$(dirname "$0")/.." && pwd)
  cd "$root"
  out=$(realpath -m "${1:?provide a new run directory}")
  shift
  session=navigation-research
  tag=$(basename "$out")
  tag="r2r-${tag#map_point_policy_r2r_iteration_}"
  if [[ ${1:-} == --expanded ]]; then
    tag="mix-${tag#r2r-map_point_policy_joint_iteration_}"
    folder=$(realpath -e "${2:?supply the verified data folder}")
    shift 2
    if [[ ${1:-} == --wait-for-stage ]]; then
      marker=$(realpath -m "${2:?supply the prerequisite exit marker}")
      test -f "$(dirname "$marker")/runner.pid"
      shift 2
      set -- --wait-for-stage "$marker" "$@"
    fi
    set -- --expanded "$folder" "$@"
  fi
  [[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid tmux window name" >&2; exit 1; }
  wake="$HOME/.local/share/research-tools/codex_wake_on_result.py"
  "$wake" --thread "${CODEX_THREAD_ID:?missing originating conversation}" --probe
  tmux has-session -t "=$session" 2>/dev/null || tmux new-session -d -s "$session" -n work -c "$root"
  windows=$(tmux list-windows -t "$session" -F '#W')
  for name in "$tag-fit" "$tag-wake"; do
    if grep -Fxq "$name" <<<"$windows"; then
      echo "Window $name already exists" >&2
      exit 1
    fi
  done
  mkdir -p "$(dirname "$out")"
  mkdir "$out"
  if [[ ${1:-} == --expanded ]]; then
    printf '%s\n' "$2" >"$out/expanded.path"
  fi
  # Snapshot the worker shell as well as Python before handing off to tmux.
  mkdir "$out/code"
  cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_k4.sh "$out/code/"
  git rev-parse HEAD > "$out/revision.txt"
  git diff HEAD -- scripts tests/test_rxr_scratch_keypoints.py tests/test_keypoint_learning.py > "$out/source.patch"
  printf "%s\n" "$CODEX_THREAD_ID" >"$out/codex-thread.txt"
  cat >"$out/wake.sh" <<'WAKE'
#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
printf '%s\n' "$$" > wake.pid
phase=r2r
detail="该进程为 R2R 对照，允许直接并行扩量。"
if [[ -e expanded.path ]]; then
  phase=joint
  detail="起点生成主路线和 4 条采样路线，评分选 1 条走完即停，途中不重选。核对候选覆盖、实选效果、同路不同表述及实际新增训练量。混合训练每轮只评完整 R2R 未见楼。训练结束选出同一最佳权重，再统一检查同楼新路线、英语 RxR、训练抽样和 512 对改写。"
fi
exec "$HOME/.local/share/research-tools/codex_wake_on_result.py" \
  --thread "$(cat codex-thread.txt)" --directory "$PWD" --progress-interval 3600 \
  --stage "runner.exit:$(cat trainer.pid)" --stage preflight.exit --stage "$phase.exit" \
  --stage verify.exit \
  --description "全图自主关键点导航。${detail}先读 reports/navigation/研究问题与证据.md 的当前问答和 runs/v3_research/PLAN.md 顶部。决策前复查旧结论、影响范围和修改价值。有新证据就更新结论及复查条件。每轮检查训练速度和提速空间。训练慢时分阶段定位瓶颈，立即修改代码加速，用相同批次实测并复核导航效果，跟进整轮耗时。运行中检查进度和真实轨迹，有依据就修改和测试，兼容更新通过 scripts/keypoint_epoch.py 在下轮生效，无需等整个实验结束。故障先修复。完整结束后并行核验回放、训练抽样、原计划与执行轨迹、同楼新路线、未见楼、长途与逐例得失，持续自主推进。保留原评分、导航方式及每小时与终态回执，不打包。" >>wake.log 2>&1
WAKE
  printf -v command '%q ' bash "$out/code/train_k4.sh" --worker "$root" "$out" "$@"
  pid=$(tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$root" -n "$tag-fit" "exec $command")
  printf '%s\n' "$pid" >"$out/trainer.pid"
  printf -v command '%q ' bash "$out/wake.sh"
  tmux new-window -d -t "$session" -c "$out" -n "$tag-wake" "exec $command"
  echo "$session:$tag-fit PID $pid, $session:$tag-wake, $out"
  exit 0
fi
root=$2
out=$3
shift 3
if [[ -e "$out/runner.pid" || -e "$out/data" ]];then
  echo "Use a fresh directory" >&2
  exit 1
fi
printf '%s\n' "$$" > "$out/runner.pid"
exec >>"$out/train.log" 2>&1
trap 'rc=$?;printf "%s\n" "$rc" > "$out/runner.exit.tmp";mv "$out/runner.exit.tmp" "$out/runner.exit"' EXIT
cd "$root"
src=$(cat runs/map_point_policy_joint_c8/source.path)
nav=$(cat runs/static_map_spatial_c9/source.path)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$nav:$out/code:$root/artifacts/static-map-20261218/deps:$src"
pool="$out/english-pool"
frozen="$root/runs/v3_research/rxr-scratch-checks/en"
cd "$src"
date -u
if [[ ${1:-} == --expanded ]]; then
  shift
  if [[ ${2:-} == --wait-for-stage ]]; then
    data=$1
    previous=$(dirname "$3")
    marker=$(basename "$3")
    shift 3
    "$root/.model/bin/python" "$out/code/keypoint_wait.py" "$previous" --markers "$marker" --pids "$(cat "$previous/runner.pid")"
    set -- "$data" "$@"
  fi
  "$root/.sim/bin/python" "$out/code/rxr_fit_pool.py" audit "$pool"
  "$root/.model/bin/python" "$out/code/train_keypoint_mix.py" "$out" "$@"
  date -u
  exit 0
fi
# Recheck R2R against the raw split, without requiring the RxR corpus.
"$root/.sim/bin/python" "$out/code/rxr_fit_pool.py" audit-r2r "$pool"
# Keep the diagnostic manifest isolated from other running processes.
test -s "$frozen/data/words/metadata.json"
"$root/.model/bin/python" "$out/code/train_k4.py" "$out" "$@"
date -u
