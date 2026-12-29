# 扩散导航实验

这里从第 20 组开始记录静态地图上的扩散关键点导航。研究结论和未解决的问题见[研究问题与证据](研究问题与证据.md)。原始地图、训练示范和共用输入缓存与历史成绩分开维护。

## 哪些问题会随方案改变

2026 年 12 月 29 日核对了 9 个保留完整逐题结果的最佳权重。每次独立训练只用正式选中的最佳权重，R2R 和英语 RxR 使用相同权重。成功要求有效 STOP 且 Habitat 测地距离严格小于 3 米。两列都是未见楼验证集。R2R 同时用于选模。

| 方案 | 选中轮次 | R2R 成功数 / 1,839 | 英语 RxR 成功数 / 3,669 |
|---|---:|---:|---:|
| 23 示范监督 | 9 | 1,105 | 1,694 |
| 26 扩量单路线 | 11 | 1,167 | 1,840 |
| 27 语言末两层 | 1 | 1,159 | 1,837 |
| 27 小评分器 | 2 | 1,130 | 1,797 |
| 27 大评分器 | 1 | 1,137 | 1,799 |
| 28 继续监督 | 2 | 1,142 | 1,855 |
| 28 成功奖励 GRPO | 1 | 1,137 | 1,853 |
| 32 联合训练 | 1 | 1,170 | 1,874 |
| 35 全量训练 | 1 | 1,181 | 1,911 |

第 23 组强化学习续训仍选中原第 9 轮，只计一次。只有汇总数的组、已清理的记录和未完成的组不参与统计。第 36 组完成正式复核后再加入。表内所有方案都用原地图，完整地图的复评单列。多组从第 26 组初始化，结果有相关性。

| 同一指令跨方案结果 | R2R | 英语 RxR |
|---|---:|---:|
| 全部成功 | 765 | 1,082 |
| 有成有败 | 691 | 1,405 |
| 全部失败 | 383 | 1,182 |

## 复查方法

[逐题对照](../../scripts/keypoint_case_history.py)按场景和指令编号核对日志、所选权重和成功数，检查第 27 组两套评分器看到的五个候选以及实际选中的路径。第 23 组只有逐题指标，分岔位置使用第 26 组以后的完整节点序列。执行路径一条严格包含另一条的完整前缀才算同路多走或少走。

[候选回放](../../scripts/keypoint_candidate_errors.py)在原图上展开有向最短路，沿用官方测距和步数限制。[配对诊断](../../scripts/keypoint_best_diagnosis.py)逐题检查可达停点，匹配同起点、朝向、目标与参考路径的三条指令。对照目标的直线间距至少 6 米，以保证两处的成功范围不重叠。使用目标标签的检查均在评测结束后离线运行。

服务器上以仓库根目录为工作目录，在 `navigation-research` 的独立 tmux 窗口运行。已核验的第 32 和 35 组回放位于 `runs/v3_research/case35/diffusion`，沿用它时从第二段开始。

```bash
set -eu
root="$PWD"
case_dir="$root/runs/v3_research/case35"
base="$root/runs/map_point_policy_joint_iteration_26_volume"
src=$(cat runs/map_point_policy_joint_c8/source.path)
mkdir -p "$case_dir/diffusion"
for arm in 32_joint 35_full; do
  joint="$root/runs/map_point_policy_joint_iteration_$arm"
  for split in r2r rxr-en; do
    tag=R
    if [ "$split" = rxr-en ]; then tag=X; fi
    PYTHONPATH="$root/scripts:$root:$src" "$root/.sim/bin/python" scripts/keypoint_candidate_errors.py \
        "$base/data/config.json" "$joint/joint/best-eval" "$split" "$case_dir/diffusion/${arm%%_*}-$tag.jsonl.gz"
  done
done

python3 scripts/keypoint_case_history.py "$case_dir/result"
PYTHONPATH="$root/scripts:$root:$src" "$root/.sim/bin/python" scripts/keypoint_best_diagnosis.py "$case_dir/result"
```

打开 `result/versions.html` 可离线查看。表格、逐题核对结果与分组统计在同一目录。训练和正式评价不读取这些诊断标签。

## 怎样复核跨方案反复翻转

[逐题分析](../../scripts/keypoint_consistency.py)固定到第 35 组的九套方案，用上表顺序计算翻转次数，另按有 3 到 6 套成功的标准复核。第 23 组没有完整路径，落点间距使用其余八套到达的最终位置，在原始可通行面上测距。用同楼、同出发位置及朝向、同参考线路和目标确定三种说法。不能用四舍五入后的误差重新判定成功。

只读取第 29 组留存的第 26 组生成器采样记录。前五条及其分数、实际选中项与第 27 组大评分器一致。该评分器独立给每条路线打分。固定第一条，把第 6 至 49 条依次每四条与第一条组成一组，用原分数重放 11 次。第 50 条只参与覆盖统计。这个对照不修改训练，不重启旧任务，也不把 50 条中出现正确答案的比例当成导航成功率。

服务器上 `case35/nine` 已有九套记录，`case35/swap` 已有第 35 组的换权重复核。以仓库根目录为工作目录，在 `navigation-research` 的独立 tmux 窗口内执行。结果存放在 `case35/repeated`，每个验证集各有逐题 CSV 和统计 JSON。

```bash
case_dir=runs/v3_research/case35
src=$(cat runs/map_point_policy_joint_c8/source.path)
PYTHONPATH="$PWD/scripts:$PWD:$src" .sim/bin/python scripts/keypoint_consistency.py \
    "$case_dir" "$case_dir/repeated"
```

## 怎样复核训练后期退步的位置

第 35 组第 1、4 轮是同一次训练内的诊断。两套权重均已保存到服务器 `runs/v3_research/case35/swap`，不把它们当作两个独立实验加入上表。固定旧图、同一批次和同一随机种子，双向交换一块参数。每套候选用两套评分器分别选择，模拟器独立重放全部有向路径。R2R 未见楼的两套原模型逐题核对原始五条路线、实际节点及成败。P 和 W 固定起点、朝向、路线、目标和批次，仅替换少数动作短语。逐题文件只列已接入的任务，汇总分母保留全部未接入任务。两套方向的差值不可相加。

在仓库根目录的独立 tmux 窗口运行下列命令。仅重做统计时，保留变量定义和最后一条命令即可。

```bash
set -eu
source runs/v3_research/abc-08/env.sh
out="$root/runs/v3_research/case35/swap"
base="$root/runs/map_point_policy_joint_iteration_26_volume"
joint="$root/runs/map_point_policy_joint_iteration_35_full"
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$src"
"$root/.model/bin/python" -P "$root/scripts/keypoint_module_swap.py" "$base" \
  "$root/runs/v3_research/adapt27/preflight" "$out" --epochs 1 4 --splits RSTYXPW
PYTHONPATH="$src:$root/scripts" "$root/.sim/bin/python" "$root/scripts/keypoint_swap_score.py" \
  "$base" "$joint" "$out" --epochs 1 4 --splits RSTYXPW
python3 "$root/scripts/keypoint_swap_tables.py" "$out" --epochs 1 4
```

## 怎样复核完整地图起点

完整地图位于 `artifacts/mp3d_complete`，导航输入位于 `runs/v3_research/diffusion-complete`。不向旧图的路线索引填入新图节点编号。先用完整地图生成节点、边、区域、物体和文本索引，逐楼验证表面路径，再按原始位姿接入。独立回放读同一已选权重，使用原成功条件和 117 边预算。完整地图结果单列在 `complete-map`，不回填历史选模表。

```bash
set -eu
source runs/v3_research/abc-08/env.sh
folder="$root/runs/v3_research/diffusion-complete"
base="$root/runs/map_point_policy_joint_iteration_26_volume"
joint="$root/runs/map_point_policy_joint_iteration_35_full"
maps="$root/artifacts/mp3d_complete"
(
  export PYTHONPATH="$root:$root/scripts:$root/artifacts/static-map-20261218/deps"
  .model/bin/python scripts/keypoint_complete_inputs.py graphs "$maps" "$folder"
  .model/bin/python scripts/keypoint_complete_inputs.py text "$base" "$folder"
  .sim/bin/python scripts/audit_exported_surfaces.py "$maps" "$root/data/scene_datasets" \
    "$folder/surface-audit.json" --workers 2 --radius 3.0
  .sim/bin/python scripts/keypoint_attach_starts.py "$folder" "$base"
)
cd "$src"
"$root/.model/bin/python" -P "$root/scripts/keypoint_surface_evaluation.py" \
  "$folder" "$base" "$joint/joint/best.pt" "$folder/replay-35"
```

## 起点所在连通区域对照

保留上面的完整地图和同一套权重，另开一个输出目录执行下列命令。只读从起点沿有向可通行边能到达的节点，连通楼梯通往的其他楼层一并保留。模型看到子图的几何点及其关联的区域、门、物体与接近点。多连通区域建筑中没有归属依据的上下文不进入子图。路线评测仍使用原地图的节点名称及正式测距。

```bash
"$root/.model/bin/python" -P "$root/scripts/keypoint_surface_evaluation.py" \
  "$folder" "$base" "$joint/joint/best.pt" "$folder/replay-35-connected" --connected
```

服务器上已经核验的两组输出位于 `diffusion-complete/35-01` 和 `diffusion-complete/35-01-connected`。逐条记录的 `scope` 包含完整和实际输入的几何点数及总节点数。这个对照只在评测期间改变输入，训练与选模沿用原有记录。
