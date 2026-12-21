# 理想到达条件下的一跳几何选点结果

先按 [StaticMap-512](static_map.md) 训练、选轮、导出 90 栋地图。默认静态记忆目录为
`runs/static_map_512/seed_173/neobert/memories`。地图源、选中轮次和配置标识绑定到数据准备记录与策略权重。静态编码器与 NeoBERT 在导航阶段冻结。
MapPointPolicy-Large-GRU 的全部在线参数从头初始化。输入只有完整地图、指令、位姿和已走过的路线。
模型不调用低层执行器，不使用 RGB、深度或碰撞事件。

## 输入与准备

在项目根目录运行。模型环境使用 `requirements-map-policy.txt`，默认通过
`.sim/bin/python` 调用 Habitat-Sim 0.3.3 的 PathFinder，仅用于离线对应和事后评分。
若 NeoBERT 在独立环境，设置 `MAP_TEXT_PYTHON`。配置文件为
`configs/map_point_policy_large_gru.yaml`，所有下述命令也可显式传入 `--config`。
需提供同一版 `artifacts/mp3d_reconverted` 官方转换地图、静态编码器导出的
`memories` 和 `split_manifest.json`、原始 [VLN-CE 指令及轨迹](https://jacobkrantz.github.io/vlnce/data)、
场景 NavMesh 和本地 NeoBERT。只读取可信的本地缓存。

```bash
python -m cognitive_vln.map_policy.prepare --pilot 15
python -m cognitive_vln.map_policy.prepare
python -m cognitive_vln.map_policy.inspect
python -m cognitive_vln.map_policy.train --stage fit
python -m cognitive_vln.map_policy.train --stage frozen
```

可预先运行 `python -m cognitive_vln.map_policy.language`，再给 prepare 传
`--reuse-words`。只复用同一新实验目录内通过权重属性和指令核对的词级缓存。
每次 prepare 均重建相邻参考序列、状态、历史和标签。

### 邻接和动作

原始图的 geometry_verified 边与静态记忆的几何边逐一核对。官方转换器已经显式写出
双向边及各自的有序路径，单向边只按记录方向通行。剔除自环，重复终点保留较短合法边。
所有相邻点均为候选，包括回头路，不使用距离、方向扇区或个数过滤。节点 ID 仅作寻址。
每次移动按原始边长累计里程，取末个有效水平段为新朝向。无有效水平位移时保留原朝向。
从边经过的有序栅格与楼层恢复区域穿越记录，包含中间经过又离开的区域。

训练与部署共用 RouteState。每条路径在初始节点写入一个 START，随后每次抵达写入一次事件。
历史输入顺序为起始标志、上次坐标系中的位移三维、转角正弦和余弦、边长、累计里程的
log1p、节点访问次数的 log1p、立即返回标志、有向边访问次数的 log1p、当前和累计跨区次数、
当前区域访问次数的 log1p、当前前向方向的 X 和 Z 分量。GRU 还使用当前节点表示和沿边经过的
区域表示，后经过的区域权重更高。训练按建筑分组，每段从头恢复因果前缀，闭环仅保留本条指令
已经产生的历史。选错后从当前节点继续。

### 路线与监督

连续起点和参考锚点在 0.85 米内按 NavMesh 表面距离接入。官方 locations 按顺序匹配锚点，
容许误差 0.60 米。每段单独在 1 米走廊内找合法有向路径，边代价包含对该段的偏离惩罚，
再用离散 Fréchet 可达判定和表面距离检查有序一致性。保留 A→B→A 回访，去掉连续重复节点。
对齐失败的指令不参与教师损失或条件命中率，原因和对应率单列。完整闭环覆盖验证集所有指令，
不因教师对齐失败而排除能接入起点的路线，起点无法接入计失败。

当前位置距任务目标的 NavMesh 最短距离严格小于 3 米，且位于满足该条件的连续尾段，
并已走完倒数第二个锚点之前的必经区间，才监督 STOP。全程都在范围内时仍需末段锚点区分，
无法区分则单列。每个继续状态唯一正例为下一相邻点，损失支持多正例。STOP 使用独立二分类
交叉熵，移动使用正确候选概率和的负对数，两项各自取有效样本均值、等权相加。
STOP 状态不计算移动损失。参考进度、距离和未来路线不进入模型。

## 在线结构

L、C、T 各自经过独立的残差适配器。将 256 维事件表示与 512 维所在节点及沿途区域上下文拼接，融合到 512 维。两层单向 GRU 只消费有效前缀，闭环逐步传递两层状态 [2, B, 512]，指令结束后同时移除该指令对应的两行状态。新指令从零状态开始。

冻结的词级特征经 LayerNorm、投影和一层 8 头语言 Transformer 编码。有效词均值仅用于初始化，与历史状态、姿态编码拼接后产生查询。三轮交互参数彼此独立。每轮按顺序读取完整有效词序列、分开标记的 C 和 T、近处与任务相关及通路三路 Local。先读取两类区域记录，再将内容与拓扑的注意力按区域相加作为 Local 偏置。三路共享本轮键值投影，在原有范围内分块累积准确的 softmax 归一化量。门控残差和前馈网络更新查询。最终融合只产生一个 512 维 Token。候选仅使用几何表示和 Token 评分，STOP 独立读取同一 Token。

## 训练与部署选轮

AdamW 以新动作序列的实际批次数计算计划步数，线性预热 5% 后余弦衰减。
每轮用 val_unseen 的教师状态选择 STOP F1 最高的阈值，同分优先靠近 0.5，写入各自模型配置。
单步最优权重按移动 Top1 和 STOP F1 的调和平均选取，同分看两项验证损失之和。
每栋未见验证建筑用固定随机种子选择至多 10 条不同轨迹，每条只取一条指令。第 1 轮、
每隔 2 轮、早停边界和结束轮评估该固定子集，按任务成功率、SPL、nDTW 依次选出
`best_rollout.pt` 作为主部署候选，单步最优另存为 `best_supervised.pt`。
主权重选择与早停都使用相同的闭环排序。连续 5 轮未改进时重新评估一次，仍未改进才停止，最多训练 20 轮。
固定子集、训练预算和每轮阈值分别保存在 validation-subset.json、data/budget.json
和 epochs.jsonl。全量复测使用已保存阈值和统一预算，不再调参。

```bash
D=runs/map_point_policy_large_gru
for name in best_supervised best_rollout; do
  for split in val_unseen val_seen; do
    python -m cognitive_vln.map_policy.evaluate --checkpoint "$D/$name.pt" --split "$split"
  done
  python -m cognitive_vln.map_policy.rollout --checkpoint "$D/$name.pt" --split val_unseen
done
python -m cognitive_vln.map_policy.export --checkpoint "$D/best_rollout.pt" --out "$D/policy.pt"
python -m cognitive_vln.map_policy.report --zip "$D/results.zip"
```

移动 Top1 统计所有应继续状态的移动头命中率，另报同时选对继续和下一点的比例。
分岔为出度至少 3，单候选单列，转弯为下一邻居方向与当前朝向夹角至少 45 度，
跨区计入途中跨界，返回指再次进入已访问节点。组别可重叠。

闭环统一移动预算取训练集最长有效路线边数的 1.5 倍向上取整。耗尽后仍允许判断一次 STOP，
若继续则记录 MOVE_LIMIT。NO_NEIGHBOR 与 NO_ATTACHMENT 也单列，均不计为成功。
成功要求主动 STOP 且目标表面距离严格小于 3 米。统计实际边路径的中间经过点是否进入范围、
最终误差、停止误差、原始边长度总和、立即折返和回访。SPL 基于映射起点和实际行进边长。
nDTW 和 SDTW 对实际边的折线和参考位置分别按 0.25 米重采样后计算，单独反映顺序一致性。
延迟统计仅使用实际批大小为 1 的决策。独立闭环按阶段记录增量峰值显存，含地图适配、读取和评分。report.json 包含静态各划分保真、运行开销、分模块参数、教师与闭环结果。归档含两组策略、静态编码器、诊断头和导出清单，全部向量与原始地图保留在服务器。模型未接受偏离状态纠错训练，闭环指标受理想到达和
完整已知地图条件影响，不能直接与上一轮使用低层执行器的成功率作模型增益比较。
