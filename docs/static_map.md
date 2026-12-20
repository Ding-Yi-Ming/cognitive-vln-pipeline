# StaticMap-IndexedMemory-v1

唯一配置为 [static_map_indexed.json](../configs/static_map_indexed.json)。离线训练使用完整地图和冻结 NeoBERT 特征。当前阶段验证保真与按索引访问，不学习压缩预算、指令读取、历史建模或动作决策。

## 运行

安装 requirements-static-map.txt 中的依赖。已有 prepared 缓存时直接训练。如需从官方转换图重建缓存，再安装 requirements-static-map-text.txt 并执行前两步。模型放在 models/NeoBERT，保留 Hugging Face 下载元数据，版本见 text.py。

```bash
python -m cognitive_vln.static_map prepare --maps maps --out prepared
python -m cognitive_vln.static_map cache-text --prepared prepared --models models
PREPARED=prepared OUT=runs/static_map_indexed_v1 bash scripts/train_static_map_indexed.sh
```

maps 下使用 train、reference_only/val_unseen、reference_only/test 各自的 manifest.json 与逐建筑 map.json。划分固定为 61、11、18 栋。只在训练集拟合词表、归一化和类别权重。检查节点 ID、文本与缓存行对齐。用 --train-only 在选轮后停止，再用同一命令加 --resume 继续验收。恢复时检查配置、代码和数据版本。文件版本依赖属性和已有来源声明，不能证明文件内容未被改写。

## 表示和监督

每栋图单独计算。两层局部图网络后，按物体、几何与接近点、边界三组做注意力聚合，分别保留有效位。直接物体另有求和分支。区域自身与聚合结果生成 C，两层区域与通路网络生成 T。两者门控回传，局部再细化一次。输出 N 行节点向量和各 R 行的 C、T，默认宽度 256。区域节点行取 C。无区域时区域表为空，空图拒绝。

C 只监督去重后的直接记录物体。未知类别、无支持目标单列，计数用 log1p。T 的基础区域距离按 1、2、3、至少 4 跳和不可达分桶。父子关系不提供物理捷径。多正例检索排除其他正确答案。固定候选用 FP32 评分。按验证集 clean loss 最小选轮，同分取早，选定后才评测测试集。

## 记忆契约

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

seed_173/neobert 下保存 history.json、last.pt、best_preservation.pt、encoder_only.pt 和 diagnostic_heads.pt。逐建筑查看 evaluation_*.json、field_coverage.json、index_validation.json 和 memory_access_report.json。export_manifest.json 单列向量及其余存储开销。memories 下每栋一个文件。旧格式拒绝加载。

用 python -m pytest -q tests/test_static_map_indexed.py 运行合成图回归。该测试使用模拟文本，无法证明真实地图精度或下游导航收益。

## 训练采样与保真报告

目标与评测协议分别为 static-map-indexed-targets-v2 和 static_map_indexed_clean_v2。更改监督协议后使用新的输出目录从头训练。模型和记忆格式保持原样。

- 每栋建筑缓存完整区域距离、成员真值、固定评测候选。训练按基础种子加轮次乘训练建筑数再加清单序号重新抽样，顺序打乱不影响结果。边预算默认 1024，超预算时按关系类型预留名额，再从余下边随机补足。区域对预算为 256。history.json 的 training.sampling 记录逐轮种子与各关系样本数。
- 仅 connected_passage 反向排除负例。完整官方图的基础区域按直接成员去重计数，无记录为零。显式 entities 为 null 表示清单未知。父组不监督，存在未标注物体时保留已知正例，屏蔽不确定的计数和缺失类别。
- 验证、测试和最终训练集报告均使用固定样本。edge_sampling 与 by_relation 的 total 为原图存储边数，sampled 为抽中数，各候选协议的 n 为有合法负例的题数，coverage 均以原图对应边数为分母。无支持时均值为空。sampled_edge_ids 可回查原边。
- object_size 按地图 X、Y、Z 轴报告尺寸 MAE，Y 为高度。position_by_kind、relative_position 和 relative_geometry 均用米。每项单独过滤无效字段。content 同时报告非零类 MAE、真实零类的存在头误报率和计数头误报率。存在 logit 大于 0 或复原计数至少 0.5 分别判正。
