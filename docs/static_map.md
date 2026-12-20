# 静态地图编码器 · H3 三级离线记忆

本文记录目前可运行的实验。[地图记忆与按需读取](map_memory.md) 说明后续研究方向。每个原始节点保留一行，同时输出可变数量的区域摘要。只缩小向量维度，尚未减少局部节点数量。

在原有 MP3D 转换结果上学习节点表示。只读取转换清单和 map.json 中的原生几何、语义和来源信息。61 栋训练，11 栋验证，18 栋测试。后两组保留 reference_only 标记。所有结果仅解释特权静态图表示，不推断导航成功率。转换过程本身的限制见 [官方地图转换](official_training_map.md)。

## 实现与数据边界

- 以 JSON 中各类的原顺序拼接 geometry.nodes、entities、regions、region_groups、portals 和全部 targets。每个 target 按所属实体与原始序号获得 approach 行。按 ID 一一导出，区域质心来自成员坐标，接近点坐标来自绑定节点。缺失位置不参加坐标和相对几何监督。坐标为 Habitat Y 向上，长度为米，面积为平方米。此转换没有原始朝向和独立的置信度，不从边路径猜测朝向。
- 不读取 decision_graph、轨迹、专家动作或覆盖审计。保留有方向的原生几何边、成员、锚点、接近点及 connected_passage 引用。相同的双向成员声明只计一次。原生边的长度、净空、宽度来自地图，位移、直线距离、单位方向来自有效端点。单向引用有带方向标签的反向消息，反向消息保留原边坐标系。所有平行边和反向边按无序端点对同时移除。仅对有记录的关系做分类。
- 原始文件保持独立，记录路径、文件属性和转换版本。训练词表与归一化只拟合训练图。缺失、未知和遮蔽分开编码。坐标或尺寸被遮蔽时同步隐藏边界框，遮蔽坐标的节点不接收可还原该坐标的边向量。
- 冻结 [NeoBERT](https://huggingface.co/chandar-lab/NeoBERT) 和 [EdgeCoder-31M](https://huggingface.co/knowledgator/EdgeCoder-31M)。加载预训练编码部分，NeoBERT 排除 MLM 头。按固定模板编码相同文本，排除 padding 和特殊标记后做均值池化并 L2 归一。记录实际参数量、配置、版本和单条与补齐批次的一致性。text_index.pt 存公共文本表、逐图 ID、文本行索引，两个同名缓存分别存向量表。训练不调用教师。
- 使用 [PyG TransformerConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.TransformerConv.html)，宽度 256、8 头、FFN 512、dropout 0.1。公共层使用相同初值，输入和输出语义适配器按各自冻结特征维度构造。两组分别优化。
- 当前契约有 5 类节点、10 种关系、17 个节点数值、7 个离散属性和 10 个边数值。没有补造朝向、路径折线、可通行性或 approach_side。地图数据及文本模型仍受各自许可约束。

## H3 入口

- [实际前向和权重](static_map_h3_design.md)
- [数据、遮蔽和候选](static_map_h3_data_contract.md)
- [训练顺序、选轮和测试](static_map_h3_experiments.md)
- [报告模板](static_map_h3_results_template.md)

`python -m cognitive_vln.static_map --help` 列出所有阶段。使用 PyTorch 2.8 和 PyG 2.7，依赖见 requirements-static-map.txt。已有完整 prepared 时无需重新建图。严格对照额外需要本地冻结文本模型和 requirements-static-map-text.txt。完整示例见 scripts/run_static_map_h3.sh。

```python
from cognitive_vln.static_map.inference import StaticMapEncoder

encoder = StaticMapEncoder("runs/E4/seed_173/neobert/export/encoder_only.pt", "cuda")
result = encoder.encode_graph(graph, text_vectors, text_metadata)
assert result["node_ids"] == graph["ids"]
assert result["embeddings"].shape[1] == result["metadata"]["memory_dim"]
```

graph 使用 data.graph 或 prepared 的原始图记录。text_vectors 必须严格按图内 ID 顺序对齐。去派生摘要的独立训练配置需要额外传入 strict_vectors。

[首轮 13 组结果与限制](../reports/static_map_h3_primary.md) 记录同预算对照、逐建筑差异与独立复读结果。
