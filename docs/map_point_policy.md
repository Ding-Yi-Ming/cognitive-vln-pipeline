# MapPointPolicy v1

从项目根目录运行。训练使用 Python 3.12、PyTorch 2.8、CUDA BF16 和
`requirements-map-policy.txt`。模拟器使用项目的 `.sim/bin/python` 与 Habitat-Sim 0.3.3，
通过进程管道交换位姿和动作。NeoBERT 若安装在独立环境，可设置
`MAP_TEXT_PYTHON`。地图缓存使用静态编码器的 `memories`、`split_manifest.json`
和 `encoder_only.pt`，P2 还需要原始预处理图和文本索引。路径集中在
`configs/map_point_policy_v1.yaml`。仅加载自己生成的本地回放文件。

## 数据与回放

按 [VLN-CE 官方数据](https://jacobkrantz.github.io/vlnce/data) 的 train、val_seen 和
val_unseen 划分准备数据。排除隐藏测试与 EnvDrop。训练前检查轨迹划分和静态训练建筑。
按 [官方任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml)
执行 0.25 米前进和 15 度转向，开启滑移。GT 的 locations 只在前进后推进索引。
使用 [Habitat PathFinder](https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html)
核对临时接入、真实有向边、参考锚点顺序和接受集合的表面距离。原始图已在静态导入时校验
geometry_verified。仅保留有效 geometry 节点与有正长度的原始通行边。
所有回放和闭环状态均采用 Habitat 原点、米、Y 轴向上、四元数 xyzw。
相对坐标使用当前旋转的逆变换。

```bash
python -m cognitive_vln.map_policy.prepare --pilot 15 --defaults
python -m cognitive_vln.map_policy.prepare --pilot 15
python -m cognitive_vln.map_policy.prepare --config configs/map_point_policy_v1.yaml
python -m cognitive_vln.map_policy.inspect
python -m cognitive_vln.map_policy.plot_routes
python -m cognitive_vln.map_policy.train --stage fit
```

前两条命令用于训练集校准，结果分别写入 pilot-defaults 和 pilot。训练建筑节点最近邻间距
P95 约 0.80 米。在 5 栋建筑的 75 条训练路线中，将接入、前视点等价和路线走廊距离从
0.75、0.35、0.50 米调到 0.85、0.55、0.60 米后，有合法正例的非终止状态从
836/1490 增至 1294/1490。沿两条路径归一化弧长同步采样并检查中间点的表面距离、
路径长度差、终点偏差和向前进展。地图未覆盖的楼层仍记为失败。标签与指标共用
一次冻结的几何协议。分岔分组以至少三个可达首段方向扇区为代理，开阔空间也会入组。
转弯分组指触发累计 45 度朝向变化的决策，直行组含起点和未触发该阈值的移动状态。
分组可以重叠。

## 主线和参照

```bash
D=runs/map_point_policy_v1
python -m cognitive_vln.map_policy.train --stage frozen
python -m cognitive_vln.map_policy.train --stage frozen --no-semantics
for model in "$D" "$D/no_semantics"; do
  for split in val_seen val_unseen; do
    python -m cognitive_vln.map_policy.evaluate --checkpoint "$model/best_supervised.pt" --split "$split"
  done
done
python -m cognitive_vln.map_policy.rollout --checkpoint "$D/best_supervised.pt" --compare "$D/last.pt" --split val_unseen
python -m cognitive_vln.map_policy.export --checkpoint "$D/best_supervised.pt" --out "$D/policy.pt"
python -m cognitive_vln.map_policy.report
```

每个片段重建从 START 到片段末尾的真实动作序列。单向 GRU 只向后续时刻传播信息。
单建筑批次共享整图，局部注意力按块精确归一化。训练保留词级 NeoBERT 隐状态，
所有 ID 仅用于寻址。无语义参照关闭 Local、C、T 及历史的嵌入输入，保留地图类型、
拓扑、几何和历史事件。方向参照按路径首段与最近实际平移的夹角余弦减去路径长度
偏离 1.5 米的绝对值排序。无平移时使用实际朝向。方向参照没有学习停止能力。

每轮输出 val_unseen 的逐建筑、逐 episode 和分组结果。Hit@1、Hit@3 和 STOP 指标
使用有监督状态。overall_hit1 以全部非终止状态为分母，未覆盖计为失败。
验证选轮使用 Hit@1 和 STOP F1 的调和平均，同分看 NLL。逐步预测保存在压缩 JSONL，
最后一项分数对应 STOP。每轮记录训练损失和梯度，评测记录批次延迟，连续执行记录单次延迟。

连续执行只收到模型选择的候选。固定执行器使用完整 NavMesh 到达临时目标，逐步记录转向、
前进、碰撞与失败。只有模型 STOP 才能成功。任务上限为 500 个实际动作和 200 次高层决策。
参考 [VLN-CE 路径指标](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/measures.py)
计算实际路径的 NE、成功率、SPL 及精确 nDTW、SDTW。比较监督最优轮和末轮，按成功率、
SPL、nDTW 依次选取闭环权重，若轮次相同只运行一次。加 `--limit 4` 可做短诊断，不参与选轮。
已知完整地图和 NavMesh 构成额外执行条件。模型不使用 RGB 或深度。视觉属性缺失的归因
需要对照原指令和地图做人工复核，避免把所有失败都归于输入缺失。

P2 仅通过下面的命令显式启动。每次更新重新执行可微地图前向，训练输出投影和区域模块，
以冻结的原表示做小权重均方保真约束。部署包包含策略权重和配置，外部仍需同一版地图、
文本骨干或对应缓存，P2 包还包含更新后的地图权重。

```bash
python -m cognitive_vln.map_policy.train --stage adapt --init runs/map_point_policy_v1/best_supervised.pt
```
