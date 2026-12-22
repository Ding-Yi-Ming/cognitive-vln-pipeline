# 多跳几何选点与独立 STOP

先按 [StaticMap-512](static_map.md) 训练、选轮、导出 90 栋地图。默认静态记忆目录为
`runs/static_map_unified/seed_173/neobert/memories`。地图源、选中轮次和配置标识绑定到数据准备记录与策略权重。静态编码器与 NeoBERT 在导航阶段冻结。
MapPointPolicy-Large-GRU 从新初始化的在线参数开始做合成路线预训练，再在人工指令上微调。输入只有完整地图、指令、位姿和已走过的路线。
模型不调用低层执行器，不使用 RGB、深度或碰撞事件。

## 输入与准备

在项目根目录运行。模型环境使用 `requirements-map-policy.txt`，默认通过
`.sim/bin/python` 调用 Habitat-Sim 0.3.3 的 PathFinder，用于离线对应、监督和事后评分。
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
.sim/bin/python -m cognitive_vln.map_policy.augmentation --config runs/map_point_policy_unified/data/config.json
"${MAP_TEXT_PYTHON:-python}" -m cognitive_vln.map_policy.language --envdrop
python -m cognitive_vln.map_policy.train --stage pretrain
python -m cognitive_vln.map_policy.train --stage frozen
```

可预先运行 `python -m cognitive_vln.map_policy.language`，再给 prepare 传
`--reuse-words`。只复用同一新实验目录内通过权重属性和指令核对的词级缓存。
每次 prepare 均重建有向通行图、参考序列、状态、历史和前视标签。

### 选点和执行

原始图的 geometry_verified 边与静态记忆的几何边逐一核对。官方转换器已经显式写出
双向边及各自的有序路径，单向边只按记录方向通行。剔除自环，重复终点保留较短合法边。
从当前图节点做有向 Dijkstra 搜索。路径总长至多 3 米，路径总长和端点直线距离都至少 0.30 米的节点均可选，包括回头路。
过近的节点仍能作为中间点。每个终点只保留一条最短路径，不做扇区或数量截断。节点 ID 仅作寻址。
候选特征保留相对位移、直线距离、单位方向、完整通行路径长度、出发方向和到访次数。
独立 STOP 概率达到阈值时结束，否则取移动头最高分点，沿对应路径逐边执行，到达该点后才再次决策。
每次移动按原始边长累计里程，取末个有效水平段为新朝向。无有效水平位移时保留原朝向。
从边经过的有序栅格与楼层恢复区域穿越记录，包含中间经过又离开的区域。

训练与部署共用 RouteState。每条路径在初始节点写入一个 START，随后每经过一条图边写入一次事件。
闭环将一次决策中所有新增事件按顺序传给两层 GRU，读取最后一个有效状态。中途不重新选点。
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
无法区分则单列。沿用一跳实验的全部教师状态及停止标签。每个应继续的状态按有序参考折线向前取 1.5 米，剩余不足时取终点。
沿用 ab74816 中的多正例判据，适配当前图上执行。终点与前视目标的直线和 NavMesh 距离都不超过 0.55 米，
且必须朝前并缩短到目标的距离。用至多 0.25 米的参考采样间隔做同步弧长检查，执行折线和参考段的长度差、
对应中间点的直线距离与表面距离均不超过 0.60 米。只有计算标签时使用未来信息。
没有合格移动点的状态仍监督继续，单列未覆盖原因，不生成替代答案。
STOP 使用独立二分类交叉熵，移动使用所有正确候选概率和的负对数，两项各自取有效样本均值、等权相加。
STOP 状态不计算移动损失。参考进度、距离和未来路线不进入模型。

## 在线结构

全图版只存一张节点表。L 读取整张表，C 和 T 引用其中相同的区域节点行。三路仍各自经过原在线残差适配器，保留原决策网络、参数量和训练设置。将 256 维事件表示与 512 维所在节点及沿途区域上下文拼接，融合到 512 维。两层单向 GRU 只消费有效前缀，闭环逐步传递两层状态 [2, B, 512]，指令结束后同时移除该指令对应的两行状态。新指令从零状态开始。

冻结的词级特征经 LayerNorm、投影和一层 8 头语言 Transformer 编码。有效词均值仅用于初始化，与历史状态、姿态编码拼接后产生查询。三轮交互参数彼此独立。每轮按顺序读取完整有效词序列、分开标记的 C 和 T、近处与任务相关及通路三路 Local。先读取两类区域记录，再将内容与拓扑的注意力按区域相加作为 Local 偏置。三路共享本轮键值投影，在原有范围内分块累积准确的 softmax 归一化量。门控残差和前馈网络更新查询。最终融合只产生一个 512 维 Token。全局移动分支使用该 Token 和 12 维几何特征打分。STOP 独立读取同一 Token。

### 候选点的局部语义

局部分支参考 [DUET 的双尺度动作融合](https://github.com/cshizhe/VLN-DUET/blob/93e8b233164bc079a6db48b8a0a78d123ec8de41/map_nav_src/models/vilmodel.py#L750-L825)。原作对全景局部动作与在线图的全局动作分别进行跨模态编码，学习门控并对齐两个动作空间。本实现改用现有静态地图，两个分支使用同一批合法候选，保留回访和独立 STOP。没有使用视觉全景、预训练导航权重或在线建图。

对每个几何落点，按直接归属找同区域、三维直线距离 4 米内最近的至多 6 个物体。只限制用于打分的物体数，移动候选仍全部保留。共享区域不能保证视线可达。准备场景时只缓存行索引。训练和闭环使用相同的坐标、节点和区域表示，不读取诊断头答案、目标或未来。每个候选查询融合几何、L、C、T、通路、接近点、到访次数和当前任务，再对物体向量及相对位移做注意力汇聚，空物体集返回零向量。候选查询对指令逐词交叉注意力，经共享网络打分。门控只从全局向量和有效候选的局部表示均值预测。训练打乱候选时同步打乱地址、几何和标签。

### 全图路线预测

R4 保留 R3 的合成预训练、进度监督和局部选点。新模块参考 [CM² 论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Georgakis_Cross-Modal_Map_Learning_for_Vision_and_Language_Navigation_CVPR_2022_paper.pdf) 和[作者的路线预测实现](https://github.com/ggeorgak11/CM2/blob/4730cfdf49c468d6632fff03ecc9cee9955e7dee/models/vln_goal_predictor.py#L33-L126)。原作在栅格语义图上用起点和语言预测路线热图与经过状态。这里使用已有的有向几何图，不补全未知地图。沿对齐路径的累计弧长取 25%、50%、75% 和终点，选择最近的参考节点。每个位置是否已经经过按其在参考序列里的步号监督，允许回访。

对每栋楼，按到已选中心的最短通行距离依次加入最远节点。所有节点都在中心的 0.5 米内或已选 192 个中心时结束。若仍有节点无法到达任何中心，继续补足。反向搜索只用于计算原图各节点到中心的有向距离，平行边保留较短边。距离表用半精度常驻，每栋楼的实际开销随地图大小变化。中心只用于预测，执行仍在原图上进行。

每个中心读取 L、所属区域的 C 和 T、相对起点与当前位置的几何信息和图距离，结合当前查询对指令逐词做交叉注意力。只屏蔽从起点不可达的中心。每个路线位置独立预测中心分布与经过概率。将四个位置的汇聚表示、未经过概率及预计距离经门控残差写回同一 512 维 Token。对合法候选，计算走到它之后距预测中心的通行距离减少量，按中心概率求期望，再按学习到的权重和未经过概率加到移动分数。当前已不可达的位置不投票，移动后变为不可达按 −3 米计。STOP 不读取候选分数。

只在训练样本中生成四个位置与经过状态的标签。按参考节点到中心的有向距离构造标准差为 1 米的归一化离散高斯分布，以 KL 散度监督位置，以二分类交叉熵监督经过状态，两项权重均为 0.2。验证和部署不读取这些标签。图上中心与对齐参考终点的距离用于诊断采样精度，正式成功率仍按原始任务目标和 NavMesh 计算。

### 从起点比较可达路线

R5 保留 R4 的四个位置分布和局部移动分支，加入路径排序。参考 [PRET 论文第 3 节及消融实验](https://arxiv.org/abs/2407.11487)、[作者的方向编码、路线匹配与候选比较模块](https://github.com/iSEE-Laboratory/VLN-PRET/blob/532b36e43592b9f31e8f6dbe81fa72836d99d300/src/model/PRET.py#L82-L180) 和 [R2R 配置](https://github.com/iSEE-Laboratory/VLN-PRET/blob/532b36e43592b9f31e8f6dbe81fa72836d99d300/run.sh)。原作从全景观测构建增量有向图，比较从起点到已发现候选的路径。这里已知地图，用各预测中心的反向最短路树构造从起点出发的路线假设。每个可达中心只取一条最短路，可能遗漏指令指定的绕行或回访。实际移动仍允许回访，不强制跟随假设路径。

- 按路径长度等分为六段，在五个内部分界处取路径上最接近的节点，等距时取靠起点一侧。短路径允许重复节点。索引按楼缓存，无需预先知道任务或终点。每个几何点和中心对保存五个节点下标，节点目录至多 32,768 行时每个下标用两个字节。不可达项单独屏蔽。
- 方向编码用两层解码器。每段以起点朝向坐标系中的位移方向、直线距离、转角、图上行程和通路属性为查询，读取该段两端的局部与区域向量。输入来自静态语义地图，省去全景图像和在线建图。
- 加入起始向量与位置嵌入后，以四层 128 维因果自注意力和词级交叉注意力逐段匹配指令。最后一个位置汇总该路线。单层 Transformer 在同起点可达中心之间比较路线，MLP 给出分数。每个训练片段只计算一次，所有状态共享。排序分支仅读取起始位姿、地图和指令，单独用终点的离散高斯分布计算 KL 散度，按状态平均，权重 0.2。
- 将路线表示融入各中心查询，以当前状态产生的门控权重将路线分数加入终点预测。保留原四位置监督、进度监督、独立 STOP 和执行预算。仅训练时读取示范标签。评测后分别检查路线排序和融合后定位，二者的图距离指标都不参与正式评分或选轮。

## 训练进度监督与合成路线

R3 以 R1 的候选融合网络为起点，取消 R2 的混合纠错采样。依据 [VLN-CE 论文第 5.2 节](https://arxiv.org/abs/2004.02857) 的消融实验，单独的进度损失有过拟合风险。R3 到 R5 将它与 EnvDrop 合成路线结合。参考 [官方传感器](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/habitat_extensions/sensors.py#L54-L94)、[CMA 进度头](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/vlnce_baselines/models/cma_policy.py#L296-L307) 和 [预训练配置](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/vlnce_baselines/config/r2r_baselines/cma_pm_aug.yaml)。

从数据目录 gt_root 下的 envdrop/envdrop.json.gz 和 envdrop/envdrop_gt.json.gz 读取官方合成数据。限定原训练建筑，使用固定随机种子打乱后保留 24,000 条指令，按小写合并空白后的文本和同建筑起终点坐标对分别去重。选定后核对原任务的起终点对没有重合。对合成数据使用独立 ID、词缓存和监督文件。对齐规则、地图和动作空间与原指令相同，无法对齐的样本不参与训练。只在合成数据上预训练一个 epoch，以控制开销。加载在线网络和训练专用的进度头，重建优化器后在全部对齐人工训练指令上微调。合成数据不参与选轮、阈值校准或移动预算的确定。

取接入图上的起点到目标的 NavMesh 最短距离为 d₀，训练状态到目标的同类距离为 dₜ，目标进度为 1 − dₜ/d₀。走远时允许进度为负。按原作对线性层使用 tanh 的 Kaiming 正态初始化和零偏置，经过 tanh 后用均方误差训练，权重为 1。这里输入是融合后的 512 维 Token。进度真值只写入训练标签，验证和闭环不产生该标签。辅助头的 513 个参数只保存在预训练检查点中，部署策略不使用进度头。正式判定仍为主动 STOP 且距原目标严格小于 3 米。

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
D=runs/map_point_policy_unified
for name in best_supervised best_rollout; do
  for split in val_unseen val_seen; do
    python -m cognitive_vln.map_policy.evaluate --checkpoint "$D/$name.pt" --split "$split"
  done
  python -m cognitive_vln.map_policy.rollout --checkpoint "$D/$name.pt" --split val_unseen
done
python -m cognitive_vln.map_policy.export --checkpoint "$D/best_rollout.pt" --out "$D/policy.pt"
python -m cognitive_vln.map_policy.report --zip "$D/results.zip"
```

移动 Top1 按正例集合判定，分别报告有覆盖的应继续状态和全部应继续状态的命中率，另报同时选对继续和落点的比例。
分岔为出度至少 3，单候选单列，转弯为下一邻居方向与当前朝向夹角至少 45 度，
跨区计入途中跨界，返回指再次进入已访问节点。组别可重叠。

闭环统一移动预算取训练集最长有效路线边数的 1.5 倍向上取整，按走过的图边计费。
到达落点恰好耗尽预算时仍允许判断一次 STOP，继续走或途中耗尽则记 MOVE_LIMIT。NO_WAYPOINT 与 NO_ATTACHMENT 单列为失败。
决策记录中的 edge_index 给出当前累计图边数。moves 统计实际走过的图边，decisions 统计高层决策，waypoint_commands 统计发出的移动命令。
归档时按图重建各个候选、移动分数最高的落点以及每条经过的边。
成功要求主动 STOP 且目标表面距离严格小于 3 米。统计实际边路径的中间经过点是否进入范围、
最终误差、停止误差、原始边长度总和、立即折返和回访。SPL 基于映射起点和实际行进边长。
nDTW 和 SDTW 对实际边的折线和参考位置分别按 0.25 米重采样后计算，单独反映顺序一致性。
延迟统计仅使用实际批大小为 1 的决策。独立闭环按阶段记录增量峰值显存，含地图适配、读取和评分。report.json 包含静态各划分保真、运行开销、分模块参数、教师与闭环结果。归档含两组策略、静态编码器、诊断头和导出清单，全部向量与原始地图保留在服务器。模型未接受偏离状态纠错训练，闭环指标受理想到达和
完整已知地图条件影响，不能直接与V1 使用低层执行器的成功率作模型增益比较。

## 多轮实验的停止条件

以 6d2c623 的全量闭环结果为基线 R0。至少完成 5 轮独立的研究改动，R1 从候选位置的语义融合开始。每轮保留按同一固定子集选出的主权重在 1,839 条 val_unseen 上的正式结果，单步选轮的权重仅供对照。每次完整复核后按顺序传入从 R0 至当前的全部目录。训练中的 epoch、工程修复和失败重试都不单独计轮。

R1 至 R5 只记录提升幅度，忽略 10 个百分点的暂停条件。若任一轮成功数达到 1,472 条（80%），保留达标模型，完成至少 5 轮后结束。若尚未达标，从 R6 结束时首次比较 R6 与 R4，随后逐轮滚动。相对两次改动前净增不足 184 条时暂停。比较使用未舍入的成功数量，下降按负值计入。每次输出写入单独文件，便于回查。

```bash
python -m cognitive_vln.map_policy.series runs/map_point_policy_multihop runs/map_point_policy_grounded runs/map_point_policy_recovery runs/map_point_policy_progress runs/map_point_policy_waypoints runs/map_point_policy_paths runs/map_point_policy_regions --out runs/map_point_policy_regions/series.json
```

本次全图对照单独记录在 `runs/map_point_policy_unified`，独立和 R5、已完成的 R6 配对比较。历史序列的暂停规则保留。全图实验的结果不追加到已经终止的自动序列。
