# StaticMap-512-v4

唯一配置为 [static_map_indexed.json](../configs/static_map_indexed.json)。离线训练使用完整地图和冻结 NeoBERT 特征。当前阶段验证保真与按索引访问，不学习压缩预算、指令读取、历史建模或动作决策。

## 运行

使用[官方地图完整转换](official_training_map.md)生成的 90 栋完整地图。可复用输入一致的原始图和冻结文本特征。所有 L/C/T 向量从完整图重算。下方 maps 对应 artifacts/mp3d_reconverted。

安装 requirements-static-map.txt 中的依赖。已有 prepared 缓存时直接训练。如需从官方转换图重建缓存，再安装 requirements-static-map-text.txt 并执行前两步。模型放在 models/NeoBERT，保留 Hugging Face 下载元数据，版本见 text.py。

```bash
python -m cognitive_vln.static_map prepare --maps maps --out prepared
python -m cognitive_vln.static_map cache-text --prepared prepared --models models
PREPARED=prepared OUT=runs/static_map_latent bash scripts/train_static_map_indexed.sh --train-only
PREPARED=prepared OUT=runs/static_map_latent bash scripts/train_static_map_indexed.sh --export-only
```

maps 下使用 train、reference_only/val_unseen、reference_only/test 各自的 manifest.json 与逐建筑 map.json。划分固定为 61、11、18 栋。只在训练集拟合词表、归一化和类别权重。检查节点 ID、文本与缓存行对齐。--train-only 在选轮后停止，--export-only 校验全部轮次并加载选中权重导出。中断续训使用 --resume。恢复时检查配置、代码和数据版本。文件版本依赖属性和已有来源声明，不能证明文件内容未被改写。

## 表示和监督

每栋图单独计算。先做四层局部图消息传递。在原地图 decision_graph 标出的关键几何点之间再做一层有向注意力。基础节点和物体接近节点各占一位，同一点可以兼有两种角色。每条高层边逐段核对原始已验证几何边的方向、连续性、终点和累计长度。边特征含相对位移、长度、段数和事件存在位。高层边只用于编码，不新增物理通行边。

### 区域怎样保留语义和布局

1. 对每个区域的全部直接归属物体，在局部表示中加入语义和相对位置。沿用已有的语义识别模块，只用训练建筑的标签与冻结文本拟合每类至多四个中心。编码时用文本、局部上下文和未知类分数计算类别概率。类别总数来自训练词表。原地图文本已包含类别和名称，诊断衡量语义保真度。
2. 同一区域的每对物体进行一次八头自注意力。每头根据查询物体的状态预测空间关系的权重，结合区域内归一化距离、仰角和水平朝向的正余弦调整注意力。缺失坐标时该对仅用内容打分。关系只在区域内部计算，复杂度随各区物体数平方之和增长。
3. 每件物体按预测的类别分布得到一个可学习的稠密嵌入。相对位置和交互后的状态通过门控逐维调整嵌入，再按区域求和。同类物体能有不同贡献，保留重复次数的影响。全部直接成员都可参与，不依赖排序或最近实例截断。没有语义支持的物体依然能通过下一步的成员注意力参与编码。
4. 区域自身和上述汇总共同生成查询，八个头各自对整个成员集合做一次交叉注意力。物体、门户、普通几何点和高层节点共享权重计算。高层节点已融合原图的角色和连接信息。物体、几何和边界的三个有效位只用于目录契约。得到的区域隐状态经四层区域与通路网络生成拓扑 T，两者门控回传后局部再细化一次。
5. 最终区域内容 C 是区域隐状态的整向量投影与门控物体汇总的逐维相加。两个分支均可写入全部 512 维，模型没有固定的计数列、坐标列或实例槽。节点记忆有 N 行，C 和 T 各有 R 行，宽度均为 512，区域节点行使用 C。无区域时区域表为空，空图拒绝。

图消息传递使用 8 头 PyG TransformerConv、256 维边特征、残差和 512→2048→512 前馈层。冻结 PyG 在禁用内部根节点投影后仍注册的 lin_skip。区域内的空间交互和成员读取采用单独的门控注意力。

### 训练与诊断

物体嵌入矩阵正交初始化。训练开始时用它的转置初始化物体读取权重，并按维度缩放初始化空间问题的类别查询。此后参数独立优化，推理时诊断头只读 C 和问题。类别和数量由全向量投影得到。物体方位使用按类别查询的描述，邻近关系使用两种描述的差异和乘积。问题不提供实际坐标、实例行或答案。导航不加载诊断头。仅用验证集选轮，目标、问题、阈值和正式导航评分不变。和先前实验比较时应注明编码与读取同步变化，另在冻结的 C 上比较同结构独立探针，按房间规模和同类同数量的匹配问题分组报告。

空间条件打分移植自 [CrossOver 的空间注意力实现](https://github.com/GradientSpaces/CrossOver/blob/e46dce2b35b053c124aaf90240d950463f6c997f/modules/layers/transformers.py#L129-L180)（[CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Sarkar_CrossOver_3D_Scene_Cross-Modal_Alignment_CVPR_2025_paper.pdf)），使用每头条件权重、对数几何先验、残差和前馈层。按本项目的 Y 轴向上坐标、分区域索引和缺失位置做适配。注意力输出投影前的逐元素 sigmoid 门控参考 [Gated Attention 的实现](https://github.com/qiuzh20/gated_attention/blob/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2/modeling_qwen3.py#L340-L365)（[NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)）。本项目使用双向地图注意力，自行设计物体写入、成员汇聚和诊断读取，未移植原工作的整套多模态预训练或因果语言模型。见[许可声明](static_map_notices.txt)。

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

目标与评测协议分别为 static-map-indexed-targets-v3 和 static_map_indexed_clean_v3。更改监督协议后使用新的输出目录从头训练。图协议为 full-static-mp3d-v7，仅接受同一版本转换且满足当前导航导出、区域归属与剪枝策略的官方地图。接近点按水平投影逐格检查，主点按物体中心水平距离选择。使用新目录重新运行 prepare、cache-text 和训练，旧图缓存及旧权重不可混用。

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
