# 扩散导航实验

这里从第 20 组开始记录静态地图上的扩散关键点导航。研究结论和未解决的问题见[研究问题与证据](研究问题与证据.md)。原始地图、训练示范和共用输入缓存与历史成绩分开维护。

## 哪些问题会随方案改变

2026 年 12 月 29 日核对了 8 个保留完整逐题结果的最佳权重。每次独立训练只用正式选中的最佳权重，R2R 和英语 RxR 使用相同权重。成功要求有效 STOP 且 Habitat 测地距离严格小于 3 米。两列都是未见楼验证集。R2R 同时用于选模。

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

第 23 组强化学习续训仍选中原第 9 轮，只计一次。只有汇总数的组、已清理的记录和未完成的组不参与统计。35、36 组完成正式复核后再加入。多组从第 26 组初始化，结果有相关性。

| 同一指令跨方案结果 | R2R | 英语 RxR |
|---|---:|---:|
| 全部成功 | 776 | 1,097 |
| 有成有败 | 670 | 1,356 |
| 全部失败 | 393 | 1,216 |

## 复查方法

[逐题对照](../../scripts/keypoint_case_history.py)按场景和指令编号核对日志、所选权重和成功数，检查第 27 组两套评分器看到的五个候选以及实际选中的路径。第 23 组只有逐题指标，分岔位置使用第 26 组以后的完整节点序列。执行路径一条严格包含另一条的完整前缀才算同路多走或少走。

[候选回放](../../scripts/keypoint_candidate_errors.py)在原图上展开有向最短路，沿用官方测距和步数限制。[配对诊断](../../scripts/keypoint_best_diagnosis.py)逐题检查可达停点，匹配同起点、朝向、目标与参考路径的三条指令。对照目标的直线间距至少 6 米，以保证两处的成功范围不重叠。使用目标标签的检查均在评测结束后离线运行。

服务器上以仓库根目录为工作目录，在 `navigation-research` 的独立 tmux 窗口运行。已核验的第 32 组回放位于 `runs/v3_research/case35/diffusion`，沿用它时从第二段开始。

```bash
set -eu
root="$PWD"
case_dir="$root/runs/v3_research/case35"
base="$root/runs/map_point_policy_joint_iteration_26_volume"
joint="$root/runs/map_point_policy_joint_iteration_32_joint"
src=$(cat runs/map_point_policy_joint_c8/source.path)
mkdir -p "$case_dir/diffusion"
for split in r2r rxr-en; do
    tag=R
    if [ "$split" = rxr-en ]; then tag=X; fi
    PYTHONPATH="$root/scripts:$root:$src" "$root/.sim/bin/python" scripts/keypoint_candidate_errors.py \
        "$base/data/config.json" "$joint/joint/best-eval" "$split" "$case_dir/diffusion/32-$tag.jsonl.gz"
done

python3 scripts/keypoint_case_history.py "$case_dir/result"
PYTHONPATH="$root/scripts:$root:$src" "$root/.sim/bin/python" scripts/keypoint_best_diagnosis.py "$case_dir/result"
```

打开 `result/versions.html` 可离线查看。表格、逐题核对结果与分组统计在同一目录。训练和正式评价不读取这些诊断标签。
