#!/usr/bin/env bash
# One matched worker, separate checks for epoch boundaries and terminal results.
set -euo pipefail
umask 077
session=navigation-research
wake="$HOME/.local/share/research-tools/codex_wake_on_result.py"
controls=(critic supervised dagger grpo)
msg="扩散导航对照或择优续训，先查 config.json 和训练目录确认臂、权重及训练目标。先读 reports/navigation/研究问题与证据.md 与 runs/v3_research/PLAN.md 顶部。每轮分析完整 R2R 的逐题得失、五候选覆盖与错选、长路线、方位与物体、训练实样和速度，区分地图证据、生成与评分。按实证提出可证伪假设再改进。只冻结继承的 NeoBERT 词嵌入和前 26 层。以正式 R2R 成功数、SPL、nDTW 择优，核对最佳回放、英语 RxR 和同楼泛化。主动修复失败，按用户指示从胜者继续迭代，保持小时与终态回执，不恢复旧组，不打包。"
if [[ -s ${2:-}/control-series || -s ${2:-}/../control-mode ]]; then
  msg="第47组独立单项对照。所有对照只读第46组joint-07原权重和全新AdamW，使用47组人工清单与单图方式。先冻结其他模块单训评分器，再等待主监督复测选模通过，随后跑supervised、dagger、grpo各一整轮，绝不用47组权重替代。完整核对实际训练、固定候选、校准、官方验证、分组得失及速度。收到单轮结果时余下阶段由队列自动接续，保持每小时和终态回执，不重复启动，不恢复旧联合队列、第46组或下载。先核对PLAN.md和研究问题与证据。"
elif [[ -s ${2:-}/decision-phase || -s ${2:-}/../decision-phase ]]; then
  msg="第47组决策阶段，等待纯监督完整终态并从复测最佳参数继承。等待期间禁止提前启用、重复启动和下载。先看继承记录，确认训练楼与指令清单、纠错位置和恢复、同前缀不同选择、每次选择两条续走、全错回退或跳过、困难对和成功率。保留监督最佳。$msg"
elif [[ -s ${2:-}/human-only || -s ${2:-}/../human-only ]]; then
  msg="第47组仅使用R2R和英语RxR。导航随机初始化，公开NeoBERT只微调尾两层和归一化。第3轮起单图编码与相对转向。保持本阶段纯监督，结束后再从最佳权重启动同前缀决策阶段，先核对最新PLAN.md与新阶段的队列，禁止重复启动。核对每轮30554条、完整R2R验证及最终分开回放。第46组第十轮已删除，下载继续暂停。$msg"
fi
case "$1" in
  --queue-decisions|--queue-controls)
    if [[ $1 == --queue-controls ]]; then
      [[ $# == 3 ]]
      archive=$(realpath -e "$3")
      test -s "$archive/joint/best.pt"
      test "$(cat "$archive/verify.exit")" = 0
    else
      [[ $# == 2 ]]
    fi
    root=$(cd "$(dirname "$0")/.." && pwd -P)
    cd "$root"
    run=$(realpath -e "$2")
    parent="$run/B"
    out="$run/decisions"
    if [[ $1 == --queue-controls ]]; then
      test "$archive" = "$root/runs/map_point_policy_joint_iteration_46_ordered/B"
      out="$run/controls"
    fi
    test "$(cat "$run/human-only")" = human-supervised-ordered
    test ! -e "$run/user-paused.json"
    test ! -e "$out"
    if test -s "$run/runner.exit"; then
      test "$(cat "$run/runner.exit")" = 0
    else
      kill -0 "$(cat "$run/runner.pid")"
    fi
    git diff --exit-code HEAD -- scripts
    git ls-files --error-unmatch scripts/keypoint_decisions.py scripts/train_human_decisions.py >/dev/null
    "$wake" --thread "$(cat "$run/codex-thread.txt")" --probe
    tmux has-session -t "=$session" 2>/dev/null || tmux new-session -d -s "$session" -n work -c "$root"
    if tmux list-windows -t "$session" -F '#W' | grep -Eq '^human-(decisions|controls)-(wait|fit|watch|critic)$'; then
      echo "Decision queue already active" >&2
      exit 1
    fi
    mkdir "$out" "$out/code"
    if [[ $1 == --queue-controls ]]; then
      printf '%s\n' "${controls[@]}" >"$out/control-series"
      printf '%s\n' "$archive" >"$out/archive.path"
    fi
    echo "wait for verified supervised best" >"$out/decision-phase"
    ln -s ../user-paused.json "$out/user-paused.json"
    cp "$run/codex-thread.txt" "$out/"
    cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_route_world.sh "$out/code/"
    git rev-parse HEAD >"$out/revision.txt"
    echo "$out/code" >"$out/active-code.path"
    job=human-$(basename "$out")
    tmux new-window -d -t "$session" -n "$job-wait" -c "$root" bash "$out/code/train_route_world.sh" --run "$root" "$out" "$parent"
    for i in {1..100}; do
      if test -s "$out/runner.pid"; then break; fi
      sleep .1
    done
    test -s "$out/runner.pid"
    tmux new-window -d -t "$session" -n "$job-watch" -c "$root" bash "$out/code/train_route_world.sh" --watch "$out"
    echo "Started $job. Attach with tmux attach -t $session" ;;
  --queue-update)
    # Only publish a complete revision. The running interpreter owns the switch.
    [[ $# == 3 && $3 =~ ^[1-9][0-9]*$ ]]
    out=$(realpath -e "$2")
    root=$(cd "$(dirname "$0")/.." && pwd -P)
    cd "$root"
    git diff --exit-code HEAD -- scripts
    test ! -e "$out/user-paused.json"
    test ! -e "$out/runner.exit"
    test -s "$out/spatial.json" || test -s "$out/ordered"
    kill -0 "$(cat "$out/trainer.pid")"
    epoch=$(printf '%02d' "$3")
    test ! -e "$out/evaluation-$epoch.exit"
    work="$out/epoch-updates/joint-$epoch"
    mkdir -p "$out/epoch-updates"
    mkdir "$work" "$work/code"
    if [[ -s "$out/ordered" ]]; then
      ln -s "$out/ordered" "$work/ordered"
    else
      ln -s "$out/spatial.json" "$work/spatial.json"
    fi
    ln -s "$out/user-paused.json" "$work/user-paused.json"
    cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_route_world.sh "$work/code/"
    git rev-parse HEAD >"$work/revision.txt"
    python3 - "$out" "$3" "$work" <<'PY'
import json
from pathlib import Path
import sys
out, n, path = sys.argv[1:]
work = Path(path)
cfg = json.loads((Path(out) / "config.json").read_text())
if cfg["arm"] != "B" or cfg["mode"] not in ("rotated-direct-and-diffusion", "ordered-masked-diffusion"):
    raise ValueError("Expected a single continuation arm")
if (Path(out) / f"evaluation-{int(n):02d}.exit").exists():
    raise ValueError("Missed update window")
record = dict(through=int(n), out=out, revision=(work / "revision.txt").read_text().strip())
tmp = work / "ready.tmp"
tmp.write_text(json.dumps(record))
tmp.replace(work / "ready.json")
print("Staged revision for epoch", int(n)+1, record)
PY
    ;;
  --feedback)
    cd "$2"
    echo "$$" > wake.pid
    exec "$wake" --thread "$(cat ../codex-thread.txt)" --directory "$PWD" \
      --stage analysis.exit --progress-interval 0 --description "本轮评测完成，主任务仍有独立回执。$msg" >>wake.log 2>&1 ;;
  --watch)
    cd "$2"
    if test -s ordered; then
      msg="顺序扩散从第 42 组迁移，五条路线均按序生成，禁止恢复起点终点先验和第 45 组空间合成数据。核对第 33 组完整混训清单和真实更新。$msg"
    fi
    echo "$$" > wake.pid
    checks=()
    if test -s control-series; then
      checks+=(--stage supervised.exit)
      for name in "${controls[@]}"; do
        checks+=(--stage "trial-$name.exit")
      done
    else
      if test -s decision-phase; then
        checks+=(--stage supervised.exit --stage inherit.exit)
      fi
      checks+=(--stage preflight.exit --stage features.exit --stage fit.exit --stage verify.exit --stage select.exit)
    fi
    exec "$wake" --thread "$(cat codex-thread.txt)" --directory "$PWD" "${checks[@]}" \
      --stage "runner.exit:$(cat runner.pid)" --progress-interval 3600 \
      --description "$msg" >>wake.log 2>&1 ;;
  --run)
    root=$2
    out=$3
    parent=$4
    exec >>"$out/train.log" 2>&1
    trap 'rc=$?; printf "%s\n" "$rc" >"$out/runner.exit"; exit "$rc"' EXIT
    echo "$$" >"$out/runner.pid"
    cd "$root"
    test ! -e "$out/user-paused.json"
    src=$(cat runs/map_point_policy_joint_c8/source.path)
    nav=$(cat runs/static_map_spatial_c9/source.path)
    code=$(cd "$(dirname "$0")" && pwd -P)
    export PYTHONPATH="$nav:$code:$root/artifacts/static-map-20261218/deps:$src"
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
    export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
    cd "$src"
    date -u
    run_control() {
      local name=$1 trial pid rc file stage
      test ! -e "$out/user-paused.json"
      trial="$out/$name"
      if [[ -s $out/trial-$name.exit && $(cat "$out/trial-$name.exit") == 0 ]]; then
        test "$(cat "$trial/comparison.exit")" = 0
        return 0
      fi
      mkdir "$trial"
      for file in codex-thread.txt user-paused.json revision.txt code; do
        ln -s "../$file" "$trial/$file"
      done
      echo "$name" >"$trial/control-mode"
      echo "Starting $name from $archive/joint/best.pt" "$(date -u)"
      "$root/.model/bin/python" "$code/train_human_decisions.py" "$root" "$archive" "$trial" \
        --objective "$name" --roster-run "$roster" >>"$trial/train.log" 2>&1 &
      pid=$!
      echo "$pid" >"$trial/trainer.pid"
      echo "$pid" >"$out/trainer.pid"
      rc=0
      wait "$pid" || rc=$?
      rm -f "$out/trainer.pid"
      echo "$rc" >"$out/trial-$name.exit"
      ((rc == 0)) || exit "$rc"
      for stage in preflight features inherit fit verify select comparison; do
        test "$(cat "$trial/$stage.exit")" = 0
      done
      echo "Verified $name" "$(date -u)"
    }
    if test -s "$out/control-series"; then
      exec 8>"$out/control.lock"
      flock -n 8
      archive=$(cat "$out/archive.path")
      roster=$(dirname "$parent")
      test "$archive" = "$root/runs/map_point_policy_joint_iteration_46_ordered/B"
      # The verifier has a bounded memory footprint. It never changes the
      # main policy or loads the active trainer's weights.
      tmux rename-window -t "$TMUX_PANE" human-controls-critic
      run_control critic
      tmux rename-window -t "$TMUX_PANE" human-controls-wait
    fi
    if test -s "$out/decision-phase"; then
      # Sleep on the actual parent worker exit. No GPU context, dataset
      # preload, experiment lock or model import until the verified finish.
      echo "Waiting for successful supervision, replay and selection at $parent"
      python3 - "$parent" "$out" <<'PYWAIT'
import json, os, select, sys
from pathlib import Path
parent, out = map(Path, sys.argv[1:])
run = parent.parent
if not (run/"runner.exit").is_file():
    try:
        fd = os.pidfd_open(int((run/"runner.pid").read_text()))
    except ProcessLookupError:
        if not (run/"runner.exit").exists():
            raise
    else:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        poller.poll()
        os.close(fd)
for stage in ("runner", "fit", "verify", "B/verify", "select"):
    if json.loads((run/f"{stage}.exit").read_text()) != 0:
        raise RuntimeError(f"Supervised {stage} failed")
if (out/"user-paused.json").exists() or not (run/"winner.json").is_file():
    raise RuntimeError("Paused or missing final model selection")
(out/"supervised.exit").write_text("0"+chr(10))
PYWAIT
      tmux rename-window -t "$TMUX_PANE" "human-$(basename "$out")-fit"
    fi
    exec 9>"$root/runs/route-adaptation.lock"
    flock -x 9
    if test -s "$out/control-series"; then
      for name in "${controls[@]:1}"; do
        run_control "$name"
      done
      exit 0
    fi
    args=()
    if test -s "$out/ordered"; then
      args+=(--ordered)
    fi
    if [[ $# == 5 ]]; then
      [[ $5 =~ ^[1-9][0-9]*$ ]]
      test "$code" = "$out/epoch-updates/joint-$(printf '%02d' "$5")/code"
      args+=(--after "$5")
    elif test -s "$out/previous.path"; then
      previous=$(cat "$out/previous.path")
      test "$(cat "$previous/runner.exit")" = 0
      test ! -e "$previous/user-paused.json"
      args+=(--previous "$previous")
    fi
    entry=train_route_world.py
    if test -s "$out/decision-phase"; then
      entry=train_human_decisions.py
    elif test -s "$out/human-only"; then
      entry=train_human_ordered.py
    fi
    "$root/.model/bin/python" "$code/$entry" "$root" "$parent" "$out" "${args[@]}" &
    echo "$!" >"$out/trainer.pid"
    wait "$!"
    date -u ;;
  *)
    [[ $# == 2 || $# == 3 ]]
    tag=world
    if [[ ${3:-} == --human-only ]]; then
      tag=human-ordered
    elif [[ ${3:-} == --ordered ]]; then
      test -s "$1/../winner.json"
      tag=world-ordered
    elif [[ -s "$1/../winner.json" && "$(basename "$1")" == B ]]; then
      tag=world-spatial
      spatial=$(realpath -e "${3:?Pass the audited training pairs}")
      test -s "$spatial"
    elif [[ $# == 3 ]]; then
      previous=$(realpath -e "$3")
      test -s "$previous/runner.pid"
      test ! -e "$previous/user-paused.json"
      tag=world-frames
    fi
    root=$(cd "$(dirname "$0")/.." && pwd -P)
    parent=$(realpath -e "$1")
    out=$(realpath -m "$2")
    test "$(cat "$parent/verify.exit")" = 0
    if [[ $tag == human-ordered ]]; then
      test -s "$parent/joint/summary.json"
      test -s "$parent/joint/best-eval/r2r/trajectories.jsonl.gz"
      test -s "$root/runs/v3_research/human47-labels/coverage.json"
    else
      test -f "$parent/joint/best.pt"
      test ! -e "$parent/user-paused.json"
    fi
    cd "$root"
    "$wake" --thread "$CODEX_THREAD_ID" --probe
    tmux has-session -t "=$session" 2>/dev/null || tmux new-session -d -s "$session" -n work -c "$root"
    if tmux list-windows -t "$session" -F '#W' | grep -Eq "^${tag}-(fit|watch)$"; then
      echo "A paired worker or watch already exists" >&2
      exit 1
    fi
    mkdir "$out"
    mkdir "$out/code"
    if [[ $tag == human-ordered ]]; then
      echo "human-supervised-ordered" >"$out/human-only"
      printf '%s\n' "$out/code" >"$out/active-code.path"
    elif [[ $tag == world-ordered ]]; then
      echo "ordered-masked-diffusion" >"$out/ordered"
      printf '%s\n' "$out/code" >"$out/active-code.path"
    elif [[ $tag == world-spatial ]]; then
      cp "$spatial" "$out/spatial.json"
    elif [[ $# == 3 ]]; then
      printf '%s\n' "$previous" > "$out/previous.path"
    fi
    cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_route_world.sh "$out/code/"
    git rev-parse HEAD >"$out/revision.txt"
    git diff HEAD -- scripts >"$out/source.patch"
    printf '%s\n' "$CODEX_THREAD_ID" >"$out/codex-thread.txt"
    tmux new-window -d -t "$session" -n "$tag-fit" -c "$root" bash "$out/code/train_route_world.sh" --run "$root" "$out" "$parent"
    for i in {1..100}; do
      if [[ -s $out/runner.pid ]]; then break; fi
      sleep .1
    done
    test -s "$out/runner.pid"
    tmux new-window -d -t "$session" -n "$tag-watch" -c "$root" bash "$out/code/train_route_world.sh" --watch "$out"
    echo "Started $out in tmux $session. Attach with tmux attach -t $session" ;;
esac
