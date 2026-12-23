# StaticMap-512-Nav2

唯一配置为 [static_map_indexed.json](../configs/static_map_indexed.json)。离线训练使用完整地图和冻结 NeoBERT 特征。当前阶段验证保真与按索引访问，不学习压缩预算、指令读取、历史建模或动作决策。

## 冻结地图对照

[U3](map_point_policy.md) 直接使用 [R6 静态地图](../reports/navigation/static/v3/区域指标对照.csv) 选中的第 22 轮权重和 90 栋地图的原始导出。复核时按原划分重建图，使用同一冻结文本缓存和编码器比对所有节点向量、区域内容和拓扑。V3 对照沿用提交 c179125 的实现。Nav2 独立训练和导出，不覆盖原有结果。

## 运行

使用[官方地图完整转换](official_training_map.md)生成的 90 栋完整地图。可复用输入一致的原始图和冻结文本特征。所有 L/C/T 向量从完整图重算。下方 maps 对应 artifacts/mp3d_reconverted。

安装 requirements-static-map.txt 中的依赖。已有 prepared 缓存时直接训练。如需从官方转换图重建缓存，再安装 requirements-static-map-text.txt 并执行前两步。模型放在 models/NeoBERT，保留 Hugging Face 下载元数据，版本见 text.py。

```bash
python -m cognitive_vln.static_map prepare --maps maps --out prepared
python -m cognitive_vln.static_map cache-text --prepared prepared --models models
export PREPARED=runs/map_point_policy_regions/prepared
export OUT=runs/static_map_spatial_c9
PARENT=runs/static_map_regions/seed_173/neobert/best_preservation.pt
bash scripts/train_static_map_indexed.sh --initialize "$PARENT" --train-only
bash scripts/train_static_map_indexed.sh --initialize "$PARENT" --export-only
```

上例从 V3 第 22 轮迁移局部图、区域主干、训练类别中心和可复用的诊断头。使用与 V3 相同的 prepared 文件，核对来源、划分、词表、文本与训练记录。续训与导出需使用同一初始化文件。若独立重建缓存并从零训练，设置 PREPARED=prepared 并在两步都省略 --initialize。

maps 下使用 train、reference_only/val_unseen、reference_only/test 各自的 manifest.json 与逐建筑 map.json。划分固定为 61、11、18 栋。只在训练集拟合词表、归一化和类别权重。检查节点 ID、文本与缓存行对齐。--train-only 在选轮后停止，--export-only 校验全部轮次并加载选中权重导出。中断续训使用 --resume。恢复时检查配置、代码和数据版本。文件版本依赖属性和已有来源声明，不能证明文件内容未被改写。

## 表示和监督

每栋图单独计算。先做四层局部图消息传递。在原地图 decision_graph 标出的关键几何点之间再做一层有向注意力。基础节点和物体接近节点各占一位，同一点可以兼有两种角色。每条高层边逐段核对原始已验证几何边的方向、连续性、终点和累计长度。边特征含相对位移、长度、段数和事件存在位。高层边只用于编码，不新增物理通行边。

区域按物体、几何与接近点、边界三组做注意力聚合，另对直接归属的关键几何点单独聚合。直接物体有求和分支。加入类别证据后得到区域隐状态，四层区域与通路网络生成 T。两者门控回传，局部再细化一次。输出 N 行节点向量和各 R 行的 C、T，宽度统一为 512。每个图块使用 8 头 PyG TransformerConv、256 维边、残差和 512→2048→512 前馈层。PyG 在禁用内部根节点投影时仍注册 lin_skip，该投影冻结。区域节点行取 C。无区域时区域表为空，空图拒绝。

### 区域向量的组成

C 是一个可学习的 512 维向量。上下文、类别和相对位置都使用完整向量，不为类别或物体预留指定维度。各直接成员的类别概率按房间累加后做 log1p，再用可训练矩阵投影。空间分支只对坐标有效、已知类别总概率超过 0.5 的物体生成位置查询。缺坐标或类别不明的物体仍参与上下文聚合。对预测为同类的多个物体，按相对坐标稳定排序，用序号调制可学习的类别向量，形成不同的稠密查询。位置由三维相对坐标经过 asinh 和可学习线性层得到。不按最近距离截断实例。

以语义和上下文混合得到的初始向量 c 为起点，将一个房间内的查询堆成 K，待写入的表示堆成 v。学习投影 P 对应 content_mix。记 A = KP，在 FP32 下求解 (AAᵀ + 0.003I)α = v − Kc，输出 c + PAᵀα。每个房间独立求解，反向传播经过求解步骤。密集房间的计算开销随物体数量上升，向量容量不足时只得到近似解。

该方法取自 [Local Linear Attention 论文第 2.1 节](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f9af970430ac401594ce01022fccb049-Abstract-Conference.html)介绍的线性回归形式。对照[官方参考实现](https://github.com/Yifei-Zuo/FlashLLA/blob/436af91eda4d9bacbb70635cbcbb1105c5efbae9/flashlla/ops/naive.py)中的正则化和 FP32 求解。这里使用无时间顺序的全房间残差回归，以较小的物体查询矩阵求解。没有采用原论文按查询重加权的因果序列运算和 Triton 内核。

初始化时使用稠密正交矩阵对齐类别写入和读出，混合矩阵按互补投影初始化，后续允许独立训练。类别特征初始放大 3 倍，上下文乘 0.45。诊断头只根据 C 估计物体数量，按问题中的类别生成查询，解码各实例的相对位置。由学习的分类器判断方位和两类物体的邻近关系。计数、类别和定位误差会传递到预测中。对比时需同时考虑编码器和诊断头的变化。

峰值学习率分别为迁移主干和对齐投影 0.000006，方位与邻近问题分类器 0.0025，跳数分类器 0.0001，其余新模块 0.00035。

V3 对冻结的 NeoBERT 地图文本按训练词表和训练标签拟合每类最多四个固定中心，最远点初始化后做至多八次聚类更新。前向按最近中心的负平方距离、可学温度、局部上下文及未知类别分数得到概率。编码输入不包含标签张量、区域答案或导航终点。原地图文本本身含物体名称与类别，因而指标衡量已有语义的保留，不能当成视觉识别或导航成功率。

### 区域通路

在原有区域网络和局部回传之间，加入两层宽度为 96 的区域通路网络。参考 [GRASS 论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/647af5f6b2538524f6c047c1d9170fd9-Abstract-Conference.html)和[官方实现](https://github.com/grass-gnn/grass/blob/ed24fbcd4d958e1b929e907b891a869d929297a4/grass/gnn.py)的随机游走结构特征、按通道加性注意力和双向边更新。这里按建筑计算 1 至 8 步精确转移概率和返回概率，使用确定的可达范围、LayerNorm 和残差回传，不做原实现的随机重连。范围只控制编码器的信息传播，不改变可选动作。通路来自原图的直接连通边或恰好关联两个基础区域的门口。

本项目另加选路辅助损失。给定相距两跳或三跳的起点和目标，用相邻出口与目标的 T 向量余弦相似度打分，温度为 0.07。所有能缩短距离的出口都算正确，跳过没有错项的样本。训练时按建筑给出权重 0.12，单独记录问题数和按样本平均的损失。固定验证和选轮不含这项损失。此阶段不使用导航指令或导航轨迹。

C 的类别和数量只统计去重后的直接记录物体，另有区域事实监督。未知类别、无支持目标单列，计数用 log1p。T 的基础区域距离按 1、2、3、至少 4 跳和不可达分桶。父子关系不提供物理捷径。多正例检索排除其他正确答案。固定候选用 FP32 评分。按验证集 clean loss 最小选轮，同分取早，选定后才评测测试集。

## 记忆契约

- decision_flags、decision_edges 和 decision_features 存储高层节点角色、有向端点和边特征，与原始边分开保存。
- 精确保留转换图的节点 ID、类型、数值、有效位、关系及其特征。坐标为 Habitat 原场景坐标，Y 向上，XZ 水平。长度为米，面积为平方米，楼层为编号，方向为单位向量。数值按输入图 FP32 保存，缺失看有效位，质心来源见 origins。
- 标签、属性、来源和文本在 records 归档。读取诊断头时不提供这些答案字段。原始照片、完整网格及未转换的源字段只在源数据归档。当前不支持额外 elevation_connectors 或任意自建图格式。
- region_rows 将区域序号映射到节点行。region_member_ptr/rows 为区域到节点的分段表，node_region_ptr/rows 反向查关联区域。来源位 1 为直接、2 为锚点、4 为派生、8 为边界，可组合。反查包含锚点关联，不能据此认定直接归属。未关联节点单列。
- 每列表达一条关系。region_passage_index 为区域序号、对侧区域或边界节点行、原始边号。region_parent_index 为子、父区域序号。object_approach_index 为物体、接近点节点行。derived_membership_index 为区域序号、物体行、接近点行。

```python
from cognitive_vln.static_map.memory import load_memory
m = load_memory(path, expected={"scene": scene})
directory = m.get_region_directory(region_ids)
members = m.get_region_members(region_ids, node_kinds=["object"])
records = m.get_node_records(members["node_ids"])
passages = m.get_region_passages(region_ids)
approaches = m.get_object_approaches(members["node_ids"])
```

## 验收

CUDA 验证、导出和独立重编码使用确定性归约，避免 BF16 放大图消息聚合的顺序差异。训练梯度计算沿用原设置。启动脚本在首次 CUDA 运算前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。独立程序也应在启动前设置该变量，已有 `:16:8` 可以保留。编码后会恢复进程级设置，避免在同一进程内并发切换训练和推理。

seed_173/neobert 下保存 history.json、last.pt、best_preservation.pt、encoder_only.pt 和 diagnostic_heads.pt。逐建筑查看 evaluation_*.json、field_coverage.json、index_validation.json 和 memory_access_report.json。export_manifest.json 单列向量及其余存储开销。memories 下每栋一个文件。旧格式拒绝加载。parameters.json 单列编码器注册参数、其中可训练的参数、诊断头及共享的冻结文本骨干。export_manifest.json 按建筑记录独立编码时间和相对常驻模型的增量峰值分配。该时间包括构造输入、前向与返回 CPU，排除写盘和二次验证。

用 python -m pytest -q tests/test_static_map_indexed.py 运行合成图回归。该测试使用模拟文本，无法证明真实地图精度或下游导航收益。

## 训练采样与保真报告

目标与评测协议分别为 static-map-indexed-targets-v3 和 static_map_indexed_clean_v3。更改监督协议后使用新的输出目录从头训练。图协议为 full-static-mp3d-v6，仅接受同一版本转换且满足当前导航导出、区域归属与剪枝策略的官方地图。接近点按水平投影逐格检查，主点按物体中心水平距离选择。使用新目录重新运行 prepare、cache-text 和训练，旧图缓存及旧权重不可混用。

- 每栋建筑缓存完整区域距离、成员真值、固定评测候选。训练按基础种子加轮次乘训练建筑数再加清单序号重新抽样，顺序打乱不影响结果。边预算默认 1024，超预算时按关系类型预留名额，再从余下边随机补足。区域对预算为 256。history.json 的 training.sampling 记录逐轮种子与各关系样本数。
- 仅 connected_passage 反向排除负例。完整官方图的基础区域按直接成员去重计数，无记录为零。显式 entities 为 null 表示清单未知。父组不监督，存在未标注物体时保留已知正例，屏蔽不确定的计数和缺失类别。
- 验证、测试和最终训练集报告均使用固定样本。edge_sampling 与 by_relation 的 total 为原图存储边数，sampled 为抽中数，各候选协议的 n 为有合法负例的题数，coverage 均以原图对应边数为分母。无支持时均值为空。sampled_edge_ids 可回查原边。
- object_size 按地图 X、Y、Z 轴报告尺寸 MAE，Y 为高度。position_by_kind、relative_position 和 relative_geometry 均用米。每项单独过滤无效字段。content 同时报告非零类 MAE、真实零类的存在头误报率和计数头误报率。存在 logit 大于 0 或复原计数至少 0.5 分别判正。

## 区域概括的独立验收

FactHead 的输入为 C 与问题。问题列依次是区域目录行、任务编号、物体类序号和参数。区域行仅索引 C。类别取训练集 object_labels，属性取训练集 attrs 序号加 2。导出的逐建筑 predictions 保留 fact_row、fact_query、fact_score 和 fact_answer。事实头仅保存在诊断头中。

- color、material、shape 绑定类别与已记录的值。缺失、未知和词表外值不会自动得到负标签。
- near 询问两个已记录类别之间是否至少有一对实例的三维中心距离不超过 1.5 米。只计算不同类别，类序号从小到大。该定义不表示通行、视线或朝向。
- object_cell、portal_cell、approach_cell 使用区域位置或已有几何成员质心作为参考点。X、Z 轴分别按小于 −1 米、闭区间 [−1,1] 米和大于 1 米分三档。格号为 3 × Z 档号 + X 档号，档号从 0 开始。门口及接近点用类别总数作占位符。缺少参考点时跳过，不根据通路推测入口位置。
- 只在有对应类别或节点记录时提问。缺少必要信息时仅保留有证据的正例。各类问题内部平衡正负样本，再平均有支持的任务，region_facts 默认权重 0.5。距离和权重是首版实验设定。
- region_facts 分项报告有效问题数、正例数、准确率和 F1。matched_pairs 限定已知类别与计数完全相同的区域，对相同问题比较正例和负例得分，严格胜出才算正确。region_fields 沿用数值头，按实际记录报告米或平方米误差，另对有尺度差异的匹配区域检查排序。region_identity 仅统计已标注的基础区域。缺乏对照时排序准确率为空。地图中没有实际面积记录时，不使用节点数推算面积。
