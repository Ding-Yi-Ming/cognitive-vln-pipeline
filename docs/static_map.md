# StaticMap-512-v5

唯一配置为 [static_map_indexed.json](../configs/static_map_indexed.json)。离线训练使用完整地图和冻结 NeoBERT 特征。当前阶段验证保真与按索引访问，不学习压缩预算、指令读取、历史建模或动作决策。

## 运行

使用[官方地图完整转换](official_training_map.md)生成的 90 栋完整地图。可复用输入一致的原始图和冻结文本特征。所有节点向量从完整图重算。下方 maps 对应 artifacts/mp3d_reconverted。

安装 requirements-static-map.txt 中的依赖。已有 prepared 缓存时直接训练。如需从官方转换图重建缓存，再安装 requirements-static-map-text.txt 并执行前两步。模型放在 models/NeoBERT，保留 Hugging Face 下载元数据，版本见 text.py。

```bash
python -m cognitive_vln.static_map prepare --maps maps --out prepared
python -m cognitive_vln.static_map cache-text --prepared prepared --models models
PREPARED=prepared OUT=runs/static_map_unified bash scripts/train_static_map_indexed.sh --train-only
PREPARED=prepared OUT=runs/static_map_unified bash scripts/train_static_map_indexed.sh --export-only
```

maps 下使用 train、reference_only/val_unseen、reference_only/test 各自的 manifest.json 与逐建筑 map.json。划分固定为 61、11、18 栋。只在训练集拟合词表、归一化和类别权重。检查节点 ID、文本与缓存行对齐。--train-only 在选轮后停止，--export-only 校验全部轮次并加载选中权重导出。中断续训使用 --resume。恢复时检查配置、代码和数据版本。文件版本依赖属性和已有来源声明，不能证明文件内容未被改写。

## 表示和监督

### 一栋建筑共用一张节点表

物体、区域、几何点、接近点和门户都占一行。每个节点输入冻结文本、类别无关的数值和有效位、节点类型及离散属性。原地图的高层节点角色进入相应几何点，原有高层边核对方向、逐段路径及长度后加入消息传递。语义先验沿用训练建筑拟合的每类至多四个文本中心，仅用于生成物体行的输入特征。前向不接收标签、计数答案或导航指令。

六组相同结构的层依次更新一张表，每组参数独立。

1. **沿地图关系传递。** 八头 TransformerConv 使用所有原始物理边、归属、跨区域连接和高层关系。保留物理边方向，其余普通关系包含带类型的反向消息。区域归属不作为注意力掩码。高层连接和注意力不增加实际可走边。
2. **全图自注意力。** 同一栋楼的所有节点在每个头内共同归一化。任意两行可以直接交互，跨楼注意力禁止。使用预归一化、每头 Q/K 归一化、根据米制坐标学习的三维旋转位置编码、缩放残差和 512→2048→512 前馈层。缺失的坐标分量置零，节点输入仍带有效位。大图用激活重算和 PyTorch 融合注意力控制显存，计算量随节点数平方增长，不裁掉远处节点。

交替注意力参考 [VGGT，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf) 和[官方聚合器](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/aggregator.py)。原工作交替处理帧内和多帧图像，表 5 的消融对象是三维重建。本项目自行实现图关系和整栋楼自注意力的交替计算，改用按地图节点学习的三维位置投影，保留原项目训练数据、损失和评测协议，从头训练。

### 读取与对照

最终仅导出 N × 512 的 node_embeddings。区域节点由 region_rows 定位，内容、空间问题、拓扑诊断头都从这些行读。内容诊断头独立预测类别存在分数和非负对数计数。诊断头不进入导航。三类成员的有效位用于目录和在线特征，编码器不按这些位拆图。

导航对照冻结此表。为固定在线模型和可训练参数，原来分别读 C 和 T 的两个适配器取得同一组区域行，再各自处理。该对照衡量整套静态编码方案的闭环表现，不能分离全局注意力、表合并、参数量和诊断头变化各自的贡献。与 [R5 等历史结果](../reports/navigation/README.md) 比较时使用固定闭环选轮、相同 1,839 条未见建筑指令和原 STOP 规则。

区域类别清单和数量只统计去重后的直接记录物体，另有区域事实监督。未知类别、无支持目标单列，计数用 log1p。拓扑诊断的基础区域距离按 1、2、3、至少 4 跳和不可达分桶。父子关系不提供物理捷径。多正例检索排除其他正确答案。固定候选用 FP32 评分。按验证集 clean loss 最小选轮，同分取早，选定后才评测测试集。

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

目标与评测协议分别为 static-map-indexed-targets-v3 和 static_map_indexed_clean_v3。更改监督协议后使用新的输出目录从头训练。图协议为 full-static-mp3d-v7，仅接受同一版本转换且满足当前导航导出、区域归属与剪枝策略的官方地图。接近点按水平投影逐格检查，主点按物体中心水平距离选择。使用新目录重新运行 prepare、cache-text 和训练，旧图缓存及旧权重不可混用。

- 每栋建筑缓存完整区域距离、成员真值、固定评测候选。训练按基础种子加轮次乘训练建筑数再加清单序号重新抽样，顺序打乱不影响结果。边预算默认 1024，超预算时按关系类型预留名额，再从余下边随机补足。区域对预算为 256。history.json 的 training.sampling 记录逐轮种子与各关系样本数。
- 仅 connected_passage 反向排除负例。完整官方图的基础区域按直接成员去重计数，无记录为零。显式 entities 为 null 表示清单未知。父组不监督，存在未标注物体时保留已知正例，屏蔽不确定的计数和缺失类别。
- 验证、测试和最终训练集报告均使用固定样本。edge_sampling 与 by_relation 的 total 为原图存储边数，sampled 为抽中数，各候选协议的 n 为有合法负例的题数，coverage 均以原图对应边数为分母。无支持时均值为空。sampled_edge_ids 可回查原边。
- object_size 按地图 X、Y、Z 轴报告尺寸 MAE，Y 为高度。position_by_kind、relative_position 和 relative_geometry 均用米。每项单独过滤无效字段。content 同时报告非零类 MAE、真实零类的存在头误报率和计数头误报率。存在 logit 大于 0 或复原计数至少 0.5 分别判正。

## 区域概括的独立验收

FactHead 的输入为区域节点向量与问题。问题列依次是区域目录行、任务编号、物体类序号和参数。区域行仅索引共享节点表中的对应行。类别取训练集 object_labels，属性取训练集 attrs 序号加 2。导出的逐建筑 predictions 保留 fact_row、fact_query、fact_score 和 fact_answer。事实头仅保存在诊断头中。

- color、material、shape 绑定类别与已记录的值。缺失、未知和词表外值不会自动得到负标签。
- near 询问两个已记录类别之间是否至少有一对实例的三维中心距离不超过 1.5 米。只计算不同类别，类序号从小到大。该定义不表示通行、视线或朝向。
- object_cell、portal_cell、approach_cell 使用区域位置或已有几何成员质心作为参考点。X、Z 轴分别按小于 −1 米、闭区间 [−1,1] 米和大于 1 米分三档。格号为 3 × Z 档号 + X 档号，档号从 0 开始。门口及接近点用类别总数作占位符。缺少参考点时跳过，不根据通路推测入口位置。
- 只在有对应类别或节点记录时提问。缺少必要信息时仅保留有证据的正例。各类问题内部平衡正负样本，再平均有支持的任务，region_facts 默认权重 0.5。距离和权重是首版实验设定。
- region_facts 分项报告有效问题数、正例数、准确率和 F1。matched_pairs 限定已知类别与计数完全相同的区域，对相同问题比较正例和负例得分，严格胜出才算正确。region_fields 沿用数值头，按实际记录报告米或平方米误差，另对有尺度差异的匹配区域检查排序。region_identity 仅统计已标注的基础区域。缺乏对照时排序准确率为空。地图中没有实际面积记录时，不使用节点数推算面积。
