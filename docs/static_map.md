# 静态地图编码器 · 局部与区域两层训练

本文记录目前可运行的实验。[地图记忆与按需读取](map_memory.md) 说明后续研究方向。每个原始节点保留一行，同时输出可变数量的区域摘要。只缩小向量维度，尚未减少局部节点数量。

在原有 MP3D 转换结果上学习节点表示。只读取转换清单和 map.json 中的原生几何、语义和来源信息。61 栋训练，11 栋验证，18 栋测试。后两组保留 reference_only 标记。所有结果仅解释特权静态图表示，不推断导航成功率。转换过程本身的限制见 [官方地图转换](official_training_map.md)。

## 实现与数据边界

- 以 JSON 中各类的原顺序拼接 geometry.nodes、entities、regions、region_groups、portals 和全部 targets。每个 target 按所属实体与原始序号获得 approach 行。按 ID 一一导出，区域质心来自成员坐标，接近点坐标来自绑定节点。缺失位置不参加坐标和相对几何监督。坐标为 Habitat Y 向上，长度为米，面积为平方米。此转换没有原始朝向和独立的置信度，不从边路径猜测朝向。
- 不读取 decision_graph、轨迹、专家动作或覆盖审计。保留有方向的原生几何边、成员、锚点、接近点及 connected_passage 引用。相同的双向成员声明只计一次。原生边的长度、净空、宽度来自地图，位移、直线距离、单位方向来自有效端点。单向引用有带方向标签的反向消息，反向消息保留原边坐标系。所有平行边和反向边按无序端点对同时移除。仅对有记录的关系做分类。
- 原始文件保持独立，记录路径、文件属性和转换版本。训练词表与归一化只拟合训练图。缺失、未知和遮蔽分开编码。坐标或尺寸被遮蔽时同步隐藏边界框，遮蔽坐标的节点不接收可还原该坐标的边向量。
- 冻结 [NeoBERT](https://huggingface.co/chandar-lab/NeoBERT) 和 [EdgeCoder-31M](https://huggingface.co/knowledgator/EdgeCoder-31M)。加载预训练编码部分，NeoBERT 排除 MLM 头。按固定模板编码相同文本，排除 padding 和特殊标记后做均值池化并 L2 归一。记录实际参数量、配置、版本和单条与补齐批次的一致性。text_index.pt 存公共文本表、逐图 ID、文本行索引，两个同名缓存分别存向量表。训练不调用教师。
- 使用 [PyG TransformerConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.TransformerConv.html)，宽度 256、8 头、FFN 512、dropout 0.1。公共层使用相同初值，输入和输出语义适配器按各自冻结特征维度构造。两组分别优化。
- 当前契约有 5 类节点、10 种关系、17 个节点数值、7 个离散属性和 10 个边数值。没有补造朝向、路径折线、可通行性或 approach_side。地图数据及文本模型仍受各自许可约束。

## 分层编码

参考 [CAIRN 第 4 节](https://arxiv.org/abs/2607.06534) 的区域查询聚合思路。此处基于 PyG 独立实现稀疏消息传递，未移植作者代码。区域预算、门口消息、内容监督和下行更新为本项目的实验设计。

1. 先移除遮蔽边，再建立各层稀疏边表，无需全图稠密注意力矩阵。两层局部网络保留物体、接近点、几何与门口锚点。两端明确归属不同单一区域时阻断局部直连。多归属或归属未知时保留原始局部连接，不承诺完全隔离。接近点沿可见物体关系继承归属。
2. 各区域共享四个可学习查询，用区域自身向量调节查询。按可见局部入边数 m 取前 `min(4, max(1, ceil(m/8)))` 个。成员和锚点分别计数。这是固定启发式预算，空区域仍有一个查询。图内没有区域时输出空摘要。
3. 每个查询仅对所属区域的可见局部引用做交叉注意力。将同一区域的查询结果均值投影回区域节点。两个高层图网络块仅处理区域、区域组和门口，支持区域直连、父子关系和经门口中转。区域上下文加回每个查询，并沿区域到成员和锚点的边更新局部表示。没有独立 Global Token。
4. 区域行等于该区域最终摘要向量的均值。完整输入增加 `contents` 多标签损失，区域行预测直接归属的物体类别集合，正负项分别平均。没有训练词表内已标注物体的区域跳过。评测报告 `region_contents.n` 和 `micro_f1`，阈值为 logit 0。指标只衡量已记录的类别，遮蔽视图不计算此项。描述排名的归一化和点积关闭自动混合精度。

## 训练与选轮

两组共用 [配置](../configs/static_map.json)。种子 173，每组 24 轮，每栋一步。完整图与遮蔽图依次反向，梯度分别乘 1 和 0.5，再裁剪为 1，执行一次 AdamW 更新。学习率 0.0003，权重衰减 0.0001，5% 预热后余弦退火。解码头只读取节点向量，成对任务按端点索引读取，具体连接任务还提供查询的关系类型。

语义和数值组各按 20% 概率采样，稀有类型也允许没有遮蔽样本。边按无序端点组以 15% 概率移除。节点损失按有目标的类型平衡，数值在各类型内按有效字段平衡。训练类别权重按频数平方根的倒数归一化。节点类型和已知离散属性只在完整输入分支监督。每图每视图最多抽取 1024 个正例，对每个有向关系固定起点和关系，从终点同类型中选 4 个不同负例，排除已有正例与起点。候选不足时跳过并统计覆盖率。负例只表示该关系未被记录。

每轮在验证集评测完整输入和一个固定遮蔽折。选轮分数为 `0.5 × 完整物体 Macro-F1 + 0.25 / (1 + 完整坐标 MAE 米数) + 0.25 × 遮蔽连接 MRR`。核心指标缺样本会报错。最终评测在两组完成训练后单独执行，按各自验证最高分的最早轮次选取权重。测试集完整输入一次，遮蔽输入五个互补节点折，边另行固定采样，跨折可能重复。只在有监督的目标上汇总，未见类别计入错误。报告包含逐建筑、逐类型、逐字段统计以及类别支持数。目标描述使用固定 28 条英文释义，在各自冻结文本空间检索，比较解码语义与原文本基线。不同文本空间的余弦仅用于组内诊断。单一种子只做初步对照。

## 使用服务器任务包

权重格式为 `static-map-local-region-1`。使用新输出目录从头训练，不能续用旧权重。已准备的原始图和冻结文本输入契约未变。历史基线见提交 `8501ceb`。结构与宽度同时变化，需增加同宽度对照才能归因。

在工程根目录使用 Python 3.12，按 GPU 环境安装匹配的 PyTorch 和 PyG。将任务包解压到实验目录后直接使用其中的 `prepared/`。无需原地图绝对路径或文本模型权重。

```bash
python -m pip install -r requirements-static-map.txt
export PREPARED=/path/to/static_map_bundle/prepared
export OUT=/path/to/new_runs
export PYTHON=python SEED=173 DEVICE=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 在固定版本的工作区中记录提交，独立源码目录可省略这一步
export STATIC_MAP_REVISION=$(git rev-parse HEAD)
bash scripts/train_static_map.sh
# 两组训练结束后单独运行
bash scripts/evaluate_static_map.sh
python scripts/pack_static_map.py --runs "$OUT" --output /path/to/static_map_results.zip
```

`OUT/seed_173/{neobert,edgecoder}/` 分别保存 config.json、history.json、latest_validation.json、last.pt 和 best.pt。中断后用 `RESUME=1 bash scripts/train_static_map.sh` 从上一个完整轮次恢复。必须保持代码版本、文件属性、种子、配置和输入一致。每步独立设定随机种子，按轮次重建建筑顺序。更改代码或配置时需新建输出目录。只启动单组可以使用 `python -m cognitive_vln.static_map train --name neobert --prepared "$PREPARED" --out "$OUT"`。默认 BF16，需要 FP32 时为两组指定同一份新配置。

按工程要求，记录源码和输入的大小、修改时间，加载模型时记录权重文件属性。保留包内已提供的内容标识为 `declared_id`，只作来源记录，未另行计算全文件校验值。程序另行核对划分、训练统计、词表、图张量、遮蔽分组、节点和文本行。可通过 `prepare` 和 `cache-text` 为新数据生成同一契约的缓存，后者需安装 `requirements-static-map-text.txt`，使用带固定版本元数据和已审核模型代码的本地目录。

## 导出与复用

配对脚本写出 selection.json、逐模型 evaluation_test.json 及汇总表。精简 ZIP 收录日志、配置和报告，权重和逐图张量保留在实验目录。每个 export 目录含独立的 encoder_only.pt、decoder_only.pt 和各图的 N×256 节点向量、原始 ID、坐标、有效性与边引用。结构化数据单独保存，重建头不读取这些数据。

```python
from cognitive_vln.static_map.inference import StaticMapEncoder

encoder = StaticMapEncoder("runs/seed_173/neobert/export/encoder_only.pt", device="cuda")
# graph 由 data.graph 生成，text_vectors 严格按 graph["ids"] 排列
result = encoder.encode_graph(graph, text_vectors, text_metadata)
assert result["node_ids"] == graph["ids"]
assert result["embeddings"].shape == (len(graph["ids"]), 256)
# 每个 region_node_index 都指向原始 node_ids 中的一行，可重复。
assert result["region_tokens"].shape == (len(result["region_node_index"]), 256)
```
