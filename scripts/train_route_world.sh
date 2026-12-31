#!/usr/bin/env bash
# One matched worker, separate checks for epoch boundaries and terminal results.
set -euo pipefail
umask 077
session=navigation-research
wake="$HOME/.local/share/research-tools/codex_wake_on_result.py"
controls=(dagger grpo critic)
refinement() {
  [[ $1 == critic-choice || $1 == dagger-selected || $1 == dagger-arrival || $1 == grpo-paired ]]
}
continuation() {
  [[ $1 == grpo || $1 == dagger || $1 == grpo-stop || $1 == grpo-peer || $1 == supervised || $1 == masked ]] || refinement "$1"
}
msg="扩散导航对照或择优续训，先查 config.json 和训练目录确认臂、权重及训练目标。先读 reports/navigation/研究问题与证据.md 与 runs/v3_research/PLAN.md 顶部。每轮分析完整 R2R 的逐题得失、五候选覆盖与错选、长路线、方位与物体、训练实样和速度，区分地图证据、生成与评分。按实证提出可证伪假设再改进。只冻结继承的 NeoBERT 词嵌入和前 26 层。以正式 R2R 成功数、SPL、nDTW 择优，核对最佳回放、英语 RxR 和同楼泛化。主动修复失败，按用户指示从胜者继续迭代，保持小时与终态回执，不恢复旧组，不打包。"
if [[ -s ${2:-}/control-series || -s ${2:-}/../control-mode ]]; then
  msg="三项对照从第46组joint-07原权重和全新AdamW分别出发，使用47组人工清单与单图方式。46组的DAgger、GRPO和单独评分器对照立即交替各跑一整轮。47组继续纯监督，到瓶颈并完成选模后只接入对照实证有效的方法，从47组最佳继续迭代。复查一直错、反复错和新错题，按证据微调训练或结构。取消单独监督续训对照。核对固定候选、校准、单图零更新、两种策略逐题得失及速度。队列自动接续，保持每小时和终态回执，不重复启动，不恢复旧联合队列、第46组或下载。先核对PLAN.md和研究问题与证据。"
elif [[ ${2:-} == */decisions-grpo-paired || ${2:-} == */decisions-grpo-paired/round-* ]]; then
  msg="第47组同监督第八轮、同AdamW和题序，实选全错时比较原动作、可信纠错和竞争动作，混合候选训练评分器。与同题序纯监督1104题和原DAgger、GRPO比较。复核纠错、恢复、全败和重复续走。$msg"
elif [[ ${2:-} == */decisions-dagger-arrival || ${2:-} == */decisions-dagger-arrival/round-* ]]; then
  msg="第47组从跨表述 GRPO 加独立评分器胜者恢复全模型训练，冻结语言前部。核对同指令的实际到达位置、评分器路径和停止证据，禁止用验证数据训练。与1124题父模型比较，保留原权重。$msg"
elif [[ ${2:-} == */decisions-grpo*/decisions-critic-choice || ${2:-} == */decisions-grpo*/decisions-critic-choice/round-* ]]; then
  msg="第47组使用已复测的 GRPO 最佳权重与对应 AdamW，仅更新评分器。题序按父模型最佳轮接续。核对固定候选、误换、长路、英语 RxR 及训练集表现。保留原模型。"
elif [[ ${2:-} == */decisions-masked/continuation-02-full || ${2:-} == */decisions-masked/continuation-02-full/round-* ]]; then
  msg="第47组遮挡诊断，从专项首轮及匹配的AdamW开始，完整地图续训同一轮。与同起点随机遮挡 continuation-02 对齐题序、地图朝向、示范、候选得失和停止。$msg"
elif [[ ${2:-} == */decisions-masked || ${2:-} == */decisions-masked/* ]]; then
  msg="第47组随机遮挡继续监督训练，核对本轮配置、抽样序号及训练数据。先分开遮区域或物体，再混合遮，实走、评分、校准和验证输入完整。与同题序纯监督、上一轮和第8轮比较，检查物体、方向、长路及训练泛化。$msg"
elif [[ ${2:-} == */decisions-supervised || ${2:-} == */decisions-supervised/round-* ]]; then
  msg="第47组从监督最佳第八轮和AdamW小学习率再做四轮纯监督训练。检查每轮两组固定1024条训练抽查与1839条R2R未见楼、判断是否过拟合，不混入GRPO或DAgger，保留并行的决策训练。$msg"
elif [[ -s ${2:-}/decision-phase || -s ${2:-}/../decision-phase ]]; then
  msg="第47组从复测后的监督最佳参数和AdamW继续。核对decision-phase指定的单项、继承和真实更新、全量人工数据和固定错题，不启用其他额外目标。保留监督最佳。$msg"
elif [[ -s ${2:-}/human-only || -s ${2:-}/../human-only ]]; then
  msg="仅使用完整地图上的R2R和英语RxR按序示范。先核对最新PLAN.md和暂停标记，按human-nearest-verified/coverage.json核对实际监督、完整R2R验证及最终分开回放。$msg"
fi
case "$1" in
  --queue-decisions|--queue-controls)
    if [[ $1 == --queue-controls ]]; then
      [[ $# == 3 || $# == 4 ]]
      if [[ $# == 4 ]]; then
        prior=$(realpath -e "$4")
        test "$(cat "$prior/inherit.exit")" = 0
        test -s "$prior/B/reference.json"
      fi
      archive=$(realpath -e "$3")
      test -s "$archive/joint/best.pt"
      test "$(cat "$archive/verify.exit")" = 0
    else
      [[ $# == 3 ]] && continuation "$3" || exit 2
      objective=$3
    fi
    root=$(cd "$(dirname "$0")/.." && pwd -P)
    cd "$root"
    run=$(realpath -e "$2")
    parent="$run/B"
    if [[ $1 == --queue-controls ]]; then
      test "$archive" = "$root/runs/map_point_policy_joint_iteration_46_ordered/B"
      out="$run/controls"
    else
      out="$run/decisions-$objective"
    fi
    roster="$run"
    if [[ ${objective:-} == dagger-arrival ]]; then
      [[ $(cat "$run/decision-phase") == critic-choice && $(cat "$run/../decision-phase") == grpo* ]]
      test "$(cat "$run/fixed-candidates.exit")" = 0
      roster=$(dirname "$(dirname "$run")")
    elif [[ ( ${objective:-} == masked || ${objective:-} == supervised ) && -s "$run/decision-phase" ]]; then
      [[ $(cat "$run/decision-phase") == masked && $(basename "$run") == decisions-masked ]]
      roster=$(dirname "$run")
      out="$run/continuation-02"
      if [[ $objective == supervised ]]; then out="$run/continuation-02-full"; fi
    elif test -s "$run/decision-phase"; then
      [[ $1 == --queue-decisions && $objective == critic-choice ]]
      [[ $(cat "$run/decision-phase") == grpo* ]]
      roster=$(dirname "$run")
    fi
    test "$(cat "$roster/human-only")" = human-supervised-ordered
    test ! -e "$roster/user-paused.json"
    test ! -e "$run/user-paused.json"
    test ! -e "$out"
    if [[ $1 == --queue-controls ]]; then
      test "$(cat "$run/features.exit")" = 0
      test -s "$run/roster.json"
    else
      control=${objective%%-*}
      for stage in runner fit verify B/verify select; do
        test "$(cat "$run/$stage.exit")" = 0
      done
      if [[ $objective != supervised && $objective != masked ]]; then
        test "$(cat "$roster/controls/runner.exit")" = 0
        test "$(cat "$roster/controls/trial-$control.exit")" = 0
        test -s "$roster/controls/$control/comparison.json"
      fi
      if [[ $objective == grpo-* ]]; then
        previous=decisions-grpo
        if [[ $objective == grpo-peer ]]; then previous=decisions-grpo-stop; fi
        for stage in runner fit verify B/verify select; do
          test "$(cat "$run/$previous/$stage.exit")" = 0
        done
      fi
      test -s "$run/winner.json"
    fi
    git diff --exit-code HEAD -- scripts
    git ls-files --error-unmatch scripts/keypoint_decisions.py scripts/train_human_decisions.py >/dev/null
    "$wake" --thread "$(cat "$run/codex-thread.txt")" --probe
    tmux has-session -t "=$session" 2>/dev/null || tmux new-session -d -s "$session" -n work -c "$root"
    # A completed run's watcher can still be delivering its terminal receipt.
    # Only a live worker can compete for the training slot.
    if [[ ${objective:-} != supervised ]] && ! refinement "${objective:-}" && tmux list-windows -t "$session" -F '#W' |
        grep -v '^human-decisions-supervised-' | grep -Eq '^human-(decisions(-[a-z]+)*|continuation-02-masked|controls)-(wait|fit|critic)$'; then
      echo "Decision queue already active" >&2
      exit 1
    fi
    mkdir "$out" "$out/code"
    if [[ $1 == --queue-controls ]]; then
      printf '%s\n' "${controls[@]}" >"$out/control-series"
      printf '%s\n' "$archive" >"$out/archive.path"
      if [[ $# == 4 ]]; then echo "$prior" >"$out/reference.path"; fi
    else
      echo "$objective" >"$out/decision-phase"
    fi
    ln -s ../user-paused.json "$out/user-paused.json"
    cp "$run/codex-thread.txt" "$out/"
    cp scripts/*.py scripts/keypoint_paths.cpp scripts/train_route_world.sh "$out/code/"
    git rev-parse HEAD >"$out/revision.txt"
    echo "$out/code" >"$out/active-code.path"
    job=human-$(basename "$out")
    if [[ $run != "$roster" ]]; then job="$job-$(cat "$run/decision-phase")"; fi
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
      checks+=(--stage initialized.exit --stage r2r.exit)
      for name in "${controls[@]}"; do
        checks+=(--stage "trial-$name.exit")
      done
    else
      if test -s decision-phase; then
        checks+=(--stage supervised.exit --stage inherit.exit)
        if [[ $(cat decision-phase) == critic-choice ]]; then
          checks+=(--stage fixed-candidates.exit)
          msg="本对照只训练评分器。锁定全部上游和校准，核对1839题候选一致及救回误换。$msg"
        fi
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
    # Load the published map reader and protocol before the frozen C8 modules.
    if [[ -s "$out/human-only" || -s "$out/decision-phase" || -s "$out/control-series" ]]; then
      export PYTHONPATH="$code:$root:$PYTHONPATH"
    fi
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
    export PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false MKL_THREADING_LAYER=SEQUENTIAL
    cd "$src"
    date -u
    if test -s "$out/control-series"; then
      exec 8>"$out/control.lock"
      flock -n 8
      archive=$(cat "$out/archive.path")
      roster=$(dirname "$parent")
      test "$archive" = "$root/runs/map_point_policy_joint_iteration_46_ordered/B"
      tmux rename-window -t "$TMUX_PANE" human-controls-fit
      for name in "${controls[@]}"; do
        trial="$out/$name"
        mkdir "$trial"
        for file in codex-thread.txt user-paused.json revision.txt code train.log; do
          ln -s "../$file" "$trial/$file"
        done
        echo "$name" >"$trial/control-mode"
      done
      args=(--objective controls --roster-run "$roster")
      if test -s "$out/reference.path"; then
        args+=(--prior "$(cat "$out/reference.path")")
      fi
      "$root/.model/bin/python" "$code/train_human_decisions.py" "$root" "$archive" "$out" "${args[@]}" &
      pid=$!
      echo "$pid" >"$out/trainer.pid"
      wait "$pid"
      for name in "${controls[@]}"; do
        test "$(cat "$out/trial-$name.exit")" = 0
        for stage in preflight features inherit fit verify select comparison; do
          test "$(cat "$out/$name/$stage.exit")" = 0
        done
      done
      date -u
      exit 0
    fi
    if test -s "$out/decision-phase"; then
      objective=$(cat "$out/decision-phase")
      continuation "$objective"
      test "$(cat "$parent/../runner.exit")" = 0
      echo 0 >"$out/supervised.exit"
    fi
    # A critic trained on a completed GRPO policy reads an immutable parent.
    # Share the supervised slot with it, keeping the two-worker limit while
    # another policy is updating in the adaptation slot.
    lock=route-adaptation
    if [[ ${objective:-} == supervised || ${objective:-} == masked ]] ||
        [[ ${objective:-} == critic-choice && -s "$out/../decision-phase" ]]; then
      lock=route-supervised
    fi
    exec 9>"$root/runs/$lock.lock"
    printf '%s waiting for %s\n' "$(date -u)" "$lock"
    flock -x 9
    test ! -e "$out/user-paused.json"
    printf '%s acquired %s\n' "$(date -u)" "$lock"
    if test -s "$out/decision-phase"; then
      job=human-$(basename "$out")
      if test -s "$out/../decision-phase"; then job="$job-$(cat "$out/../decision-phase")"; fi
      tmux rename-window -t "$TMUX_PANE" "$job-fit"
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
      args+=(--from-supervised --objective "$objective")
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
      test -s "$root/runs/v3_research/human-nearest-verified/coverage.json"
      test "$(cat "$root/runs/v3_research/human-nearest-verified/done.exit")" = 0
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
