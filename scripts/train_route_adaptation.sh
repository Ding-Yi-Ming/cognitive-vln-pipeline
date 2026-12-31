#!/usr/bin/env bash
# Run an adaptation or a frozen candidate sweep in its own recoverable window.
set -euo pipefail
umask 077

if [[ ${1:-} != --worker ]]; then
  [[ $# == 5 || ( $# == 6 && ( ${5:-} == sweep || ${5:-} == ranking || ${5:-} == transfer || ${5:-} == replan ) ) || ( $# == 7 && ${5:-} == policy ) ]] || {
    echo "Usage: $0 parent snapshot prepared output {replan full_run|full|joint|fixed-reader|transfer catalog|language|ranking [endpoint_policy]|control|policy [previous extra_epochs]|sweep ranking_dir}" >&2
    exit 1
  }
  root=$(cd "$(dirname "$0")/.." && pwd -P)
  cd "$root"
  base=$(realpath -e "$1")
  snapshot=$(realpath -e "$2")
  prepared=$(realpath -e "$3")
  out=$(realpath -m "$4")
  mode=$5
  extra=()
  if [[ $mode == sweep ]]; then
    rank=$(realpath -e "${6:?missing ranking directory}")
    test "$(cat "$rank/verify.exit")" = 0
    test -s "$rank/endpoint/best.pt"
    extra+=("$rank")
  elif [[ $mode == replan ]]; then
    parent=$(realpath -e "${6:?missing full run}")
    test "$(cat "$parent/mode.txt")" = full
    test ! -e "$parent/user-paused.json"
    test -s "$parent/runner.pid"
    test -s "$prepared/../endpoint-only/verified.json"
    extra+=("$parent")
  elif [[ $mode == transfer ]]; then
    catalog=$(realpath -e "${6:?missing training catalog}")
    test -s "$prepared/../endpoint-only/verified.json"
    test -s "$catalog/pool/verified.json"
    test -s "$catalog/joined/verified.json"
    extra+=("$catalog")
  elif [[ $mode == ranking || $mode == joint || $mode == fixed-reader || $mode == full ]]; then
    test -s "$prepared/../endpoint-only/verified.json"
    if [[ $# == 6 ]]; then
      policy=$(realpath -e "$6")
      test "$(cat "$policy/mode.txt")" = policy
      test ! -e "$policy/user-paused.json"
      extra+=(--with-policy "$policy")
    fi
  elif [[ $mode == policy && $# == 7 ]]; then
    previous=$(realpath -e "$6")
    [[ $7 =~ ^[1-9][0-9]*$ ]]
    test "$(cat "$previous/mode.txt")" = policy
    test "$(cat "$previous/runner.exit")" = 0
    test ! -e "$previous/user-paused.json"
    test -s "$previous/endpoint_grpo/latest.pt"
    extra+=(--resume "$previous" --extra-epochs "$7")
  else
    [[ $mode == language || $mode == ranking || $mode == control || $mode == policy ]]
  fi
  test -s "$snapshot/best.json"
  test "$(cat "$prepared/runner.exit")" = 0
  test -d "$(cat "$prepared/cache.path")"
  session=navigation-research
  tag="transfer-$(basename "$out" | sed 's/^map_point_policy_joint_iteration_//')"
  [[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]]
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
  mkdir "$out"
  mkdir "$out/code"
  cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_route_adaptation.sh "$out/code/"
  git rev-parse HEAD >"$out/revision.txt"
  git diff HEAD -- scripts >"$out/source.patch"
  printf '%s\n' "$CODEX_THREAD_ID" >"$out/codex-thread.txt"
  printf '%s\n' "$mode" >"$out/mode.txt"
  if [[ $mode == replan ]]; then
    printf '%s\n' "$parent" >"$out/parent.path"
  fi
  if [[ $mode == transfer && ${TRANSFER_CONCURRENT:-0} == 1 ]]; then
    touch "$out/parallel-requested"
  fi
  if [[ $mode == policy && $# == 7 ]]; then
    printf '%s\n' "$7" >"$out/extra-epochs.txt"
  fi
  cat >"$out/wake.sh" <<'WAKE'
#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
printf '%s\n' "$$" >wake.pid
stages=(--stage preflight.exit)
case "$(cat mode.txt)" in
  full|replan) stages+=(--stage surface.exit) ;;
esac
message="导航继承权重对照 $(cat mode.txt)。先看 reports/navigation/研究问题与证据.md 及 runs/v3_research/PLAN.md 顶部。不恢复第 25、28、29 组。优先修复故障，核查速度、梯度、冻结参数与真实执行。对照第 26 组第 11 轮，按实验类型查语言零更新、纯终点评分器与未更新覆盖分的逐例得失，或历史纯监督与仅终点动作 GRPO 对照、有效奖励和训练更新前的梯度方向。完整核对未见楼、同楼新路线、英语 RxR、长途与同路新表述。评分器和策略各跑完六轮，后续从已验证的最佳权重初始化并继承已验证的改进，保持原评价标准和每小时、终态回执。持续自主推进，不打包。"
if [[ $(cat mode.txt) == sweep ]]; then
  stages=(--stage generate.exit)
  message="导航同权重多候选评测。先看 reports/navigation/研究问题与证据.md 及 runs/v3_research/PLAN.md 顶部。先处理可恢复的异常。核对第 26 组第 11 轮单路线和纯终点评分器的五候选实测复现，比较 1、5、10、20、50 条的实际成功、候选覆盖、逐例得失、重复、长途、同楼与未见楼和计时。核对英语 RxR、同路新说法和训练抽样。根据结果提出并直接开展下一项训练，不恢复第 25 组，不打包，保留小时及终态回执。"
elif [[ $(cat mode.txt) != control ]]; then
  stages+=(--stage features.exit --stage fit.exit)
  if [[ $(cat mode.txt) == transfer ]]; then
    message="导航第 33 组。阅读研究问题与证据及 PLAN.md 顶部，逐轮对照第 32 组相同初始化。核查扩大数据、全错组纠错和联合训练的批次、速度、成功率、逐例得失及泛化，监督须覆盖单点 ScaleVLN 和组合长路线。失败时从已验证状态修复，保留每小时和终态回执，不恢复用户已停止的旧组，不打包。"
  elif [[ $(cat mode.txt) == fixed-reader ]]; then
    stages+=(--stage coverage.exit)
    message="导航第 34 组固定读图交互对照。查研究问题与证据和 PLAN.md 顶部。核对第 32 组同初始化、同批次与更新数，检查冻结读图权重、语言和评分器梯度、六轮速度与完整验证、最佳回放、同路多说法、长途及英语 RxR。coverage.json 仅为相同候选的评分对照。继续自主推进，保留小时和终态回执，不恢复用户已停止的旧组，不打包。"
  elif [[ $(cat mode.txt) == replan ]]; then
    stages+=(--stage review.exit)
    message="导航第 36 组。等待第 35 组全量训练及独立复核成功，再继承最佳权重全量训练。核查整组全错监督、同起点多指令、候选覆盖、拒绝准确率与召回、替换带来的新增和丢失、长途及英语 RxR。检查训练速度、梯度和评测复现。读取研究问题与证据和 PLAN.md。保留每小时和终态回执，勿恢复已删的第 33、34 组，不打包。"
  elif [[ $(cat mode.txt) == full ]]; then
    message="导航第 35 组全量解冻。先看研究问题与证据及 PLAN.md。核实地图、指令端 NeoBERT 词嵌入、28 层及归一化、读图、扩散、评分的梯度及参数实变。相同初始权重和每轮 30,047 条次，对比第 32 组，按方案而非按轮次统计同题新增和丢失。分别分析候选覆盖和选路，核查长途、换说法及英语 RxR。失败从已验证状态修复，保留小时和终态回执，不打包。"
  elif [[ $(cat mode.txt) == joint ]]; then
    message="导航第 32 组联合训练。先读研究问题与证据和 PLAN.md 顶部。第 25、28、29、30、31 组不再启动。先处理异常，核对每轮的速度、同路分组、在线真实终点奖励、评分器与生成器交替更新、语言末两层梯度和冻结状态。完整验证六轮及最佳权重复现，对照第 26 组第 11 轮、未训练五候选、同路多说法、长短途和英语 RxR 泛化。保留每小时及终态回执，继续自主推进，不打包。"
  elif [[ $(cat mode.txt) == ranking ]]; then
    message="导航对照候选终点。先读研究问题与证据及 PLAN.md 顶部，核验独立读图、实际分岔、同一终点去重、提前停/走过头/邻室标签，以及 660 条新增英语训练指令的候选。比较第 26 组、覆盖分、第 30 组和本次评分器；如配置 joint-evaluation.json，同时核验与 GRPO 最佳权重联合的逐例得失。不要恢复第 25、28、29 组，不打包。每小时和终态检查训练速度、全量验证和泛化。"
  elif [[ -s extra-epochs.txt ]]; then
    message="导航终点 GRPO 续训。先读研究问题与证据、PLAN.md 顶部。第 25、29 组已停，不启动、不恢复、不发回执。用户要求继续训练，按 resume.json 核对追加的 $(cat extra-epochs.txt) 轮，避免中途早停。失败先修复，从已有权重及优化器接续。核验逐轮训练速度、奖励梯度、实际执行和完整验证，比较第 26 组第 11 轮及第 28 组前两轮，报告各自最佳、最后一轮与泛化表现，若仍有上升趋势继续判断续训。保留小时和终态回执，不打包。"
  fi
fi
exec "$HOME/.local/share/research-tools/codex_wake_on_result.py" \
  --thread "$(cat codex-thread.txt)" --directory "$PWD" --progress-interval 3600 \
  --stage "runner.exit:$(cat trainer.pid)" "${stages[@]}" --stage verify.exit \
  --description "$message" >>wake.log 2>&1
WAKE
  printf -v command '%q ' bash "$out/code/train_route_adaptation.sh" --worker "$root" "$out" "$base" "$snapshot" "$prepared" "$mode" "${extra[@]}"
  pid=$(tmux new-window -dP -F '#{pane_pid}' -t "$session" -c "$root" -n "$tag-fit" "exec $command")
  printf '%s\n' "$pid" >"$out/trainer.pid"
  printf -v command '%q ' bash "$out/wake.sh"
  tmux new-window -d -t "$session" -c "$out" -n "$tag-wake" "exec $command"
  echo "$session:$tag-fit PID $pid, $session:$tag-wake, $out"
  exit 0
fi
root=$2
out=$3
test ! -e "$out/runner.pid"
printf '%s\n' "$$" >"$out/runner.pid"
exec >>"$out/train.log" 2>&1
trap 'rc=$?;printf "%s\n" "$rc" >"$out/runner.exit.tmp";mv "$out/runner.exit.tmp" "$out/runner.exit"' EXIT
cd "$root"
# The transfer study writes a separate run and reads the same immutable
# demonstration cache. Allow a second slot only on an explicit capacity check.
slot=route-adaptation
if [[ $7 == replan ]]; then
  test "$(cat "$out/parent.path")" = "$8"
  "$root/.model/bin/python" -u "$out/code/keypoint_wait.py" "$8" --markers runner.exit --pids "$(cat "$8/runner.pid")"
  test "$(cat "$8/verify.exit")" = 0
  test -s "$8/joint/summary.json"
  test -s "$8/joint/best.pt"
fi
if [[ $7 == transfer && -f $out/parallel-requested ]]; then
  free_gpu=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
  limit=$(cat /sys/fs/cgroup/memory.max)
  used=$(awk '$1=="anon" || $1=="shmem" || $1=="kernel" {n+=$2} END{printf "%.0f",n}' /sys/fs/cgroup/memory.stat)
  if [[ $limit =~ ^[0-9]+$ ]] && (( free_gpu >= 46080 && limit-used >= 15*1024**3 )); then
    slot=route-transfer
  fi
fi
exec 9>"$root/runs/$slot.lock"
echo "Waiting for $slot slot $(date -u)"
flock -x 9
test ! -e "$out/user-paused.json"
echo "Acquired $slot slot $(date -u)"
src=$(cat runs/map_point_policy_joint_c8/source.path)
nav=$(cat runs/static_map_spatial_c9/source.path)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONPATH="$nav:$out/code:$root/artifacts/static-map-20261218/deps:$src"
cd "$src"
date -u
if [[ $7 == sweep ]]; then
  args=("$out/code/keypoint_candidate_sweep.py" "$4" "$5" "$6" "$8" "$out")
  phase=generate
  trap 'rc=$?; printf "%s\n" "$rc" >"$out/$phase.exit"; exit "$rc"' ERR
  "$root/.model/bin/python" "${args[@]}"
  printf '0\n' >"$out/generate.exit"
  phase=verify
  PYTHONPATH="$src" "$root/.sim/bin/python" "${args[@]}" --score
  printf '0\n' >"$out/verify.exit"
elif [[ $7 == transfer ]]; then
  "$root/.model/bin/python" "$out/code/train_route_transfer.py" "$4" "$5" "$6" "$out" "$8"
elif [[ $7 == replan ]]; then
  "$root/.model/bin/python" "$out/code/train_joint_endpoints.py" "$4" "$5" "$6" "$out" --full --parent "$8"
  trap 'rc=$?; printf "%s\n" "$rc" >"$out/review.exit"; exit "$rc"' ERR
  PYTHONPATH="$src" "$root/.sim/bin/python" "$out/code/keypoint_replan_audit.py" "$out" "$4/data/config.json"
  printf '0\n' >"$out/review.exit"
elif [[ $7 == full ]]; then
  "$root/.model/bin/python" "$out/code/train_joint_endpoints.py" "$4" "$5" "$6" "$out" --full
elif [[ $7 == joint ]]; then
  "$root/.model/bin/python" "$out/code/train_joint_endpoints.py" "$4" "$5" "$6" "$out"
elif [[ $7 == fixed-reader ]]; then
  "$root/.model/bin/python" "$out/code/train_joint_endpoints.py" "$4" "$5" "$6" "$out" --fixed-reader
  trap 'rc=$?; printf "%s\n" "$rc" >"$out/coverage.exit"; exit "$rc"' ERR
  PYTHONPATH="$src" "$root/.sim/bin/python" "$out/code/keypoint_reader_coverage.py" "$out" "$4/data/config.json"
  printf '0\n' >"$out/coverage.exit"
else
  "$root/.model/bin/python" "$out/code/train_route_adaptation.py" "$4" "$5" "$6" "$out" "$7" "${@:8}"
fi
if [[ $7 == full || $7 == replan ]]; then
  # Keep the matched training control immutable. Replay the very same
  # selected weights on the complete geometry after releasing the trainer.
  trap 'rc=$?; printf "%s\n" "$rc" >"$out/surface.exit"; exit "$rc"' ERR
  test ! -e "$out/user-paused.json"
  "$root/.model/bin/python" "$out/code/keypoint_surface_evaluation.py" \
    "$root/runs/v3_research/diffusion-landing-v8" "$4" "$out/joint/best.pt" "$out/complete-map"
  printf '0\n' >"$out/surface.exit"
fi
date -u
