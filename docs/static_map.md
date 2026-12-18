# 完整静态地图编码器对照

在原有 MP3D 转换结果上学习节点表示。只读取转换清单和 map.json 中的原生几何、语义和来源信息。61 栋训练，11 栋验证，18 栋测试。后两组保留 reference_only 标记。所有结果仅解释特权静态图表示，不推断导航成功率。转换过程本身的限制见 [官方地图转换](official_training_map.md)。

## 实现与数据边界

- 以 JSON 中各类的原顺序拼接 geometry.nodes、entities、regions、region_groups、portals 和全部 targets。每个 target 按所属实体与原始序号获得 approach 行。按 ID 一一导出，区域质心来自成员坐标，接近点坐标来自绑定节点。缺失位置不参加坐标和相对几何监督。坐标为 Habitat Y 向上，长度为米，面积为平方米。此转换没有原始朝向和独立的置信度，不从边路径猜测朝向。
- 不读取 decision_graph、轨迹、专家动作或覆盖审计。保留有方向的原生几何边、成员、锚点、接近点及 connected_passage 引用。相同的双向成员声明只计一次。原生边的长度、净空、宽度来自地图，位移、直线距离、单位方向来自有效端点。单向引用有带方向标签的反向消息，反向消息保留原边坐标系。所有平行边和反向边按无序端点对同时移除。仅对有记录的关系做分类。
- 原始文件保持独立，记录路径、文件属性和转换版本。训练词表与归一化只拟合训练图。缺失、未知和遮蔽分开编码。坐标或尺寸被遮蔽时同步隐藏边界框，遮蔽坐标的节点不接收可还原该坐标的边向量。
- 冻结 [NeoBERT](https://huggingface.co/chandar-lab/NeoBERT) 和 [EdgeCoder-31M](https://huggingface.co/knowledgator/EdgeCoder-31M)。加载预训练编码部分，NeoBERT 排除 MLM 头。按固定模板编码相同文本，排除 padding 和特殊标记后做均值池化并 L2 归一。记录实际参数量、配置、版本和单条与补齐批次的一致性。text_index.pt 存公共文本表、逐图 ID、文本行索引，两个同名缓存分别存向量表。训练不调用教师。
- 直接使用 [PyG TransformerConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.TransformerConv.html) 的键和值边特征注入。四个预归一化残差块，8 个 128 维头，隐藏和输出 1024，FFN 2048。借鉴 [GraphMAE](https://arxiv.org/abs/2205.10803) 的遮蔽特征重建，按本任务改为字段分组、已知边分类、相对几何与余弦重建。共享的是结构与初值，参数独立。临时语义头使用本组文本投影权重的转置。
- 每栋一步，24 轮，种子 173，AdamW，峰值学习率 0.0003，衰减 0.0001，5% 预热后余弦退火，全局梯度范数截断到 1。按两张训练图试跑的初始梯度固定属性、语义、关系、相对几何权重为 0.125、4、1、4。history.json 记录加权项对节点表示的梯度范数和各项未加权损失。每轮按固定种子重设顺序和随机数，允许从同版本最近完整轮恢复。CUDA 稀疏聚合可能有浮点差异。

## 评测

每栋用 5 个互补的 20% 分组轮流遮蔽语义、位置、尺寸和其他数值字段，边界框按上述联动遮蔽。每组另随机抽取约 15% 的无序端点对，组间可重复。类别及描述匹配只评测自身文本被隐藏的节点。未见类别作为错误，宏 F1 只平均在真值中出现的类。有效性以字段存在为正例。数值误差在还原单位后按有效标量汇总。

固定 28 条英文释义独立于教师重建目标，描述只进入评测。将每条描述作为无几何、无邻居的物体输入本组编码器，中心化候选表示，在最终 1024 维空间按余弦检索。只计有对应描述的物体。另比较跨建筑同类对和异类对的平均余弦差。此项为类别级语义验证，未做人工逐实例盲审。导出后单独复算完整无遮蔽图的语义指标。

按几何、节点类别宏 F1、关系宏 F1 和描述 MRR 等权平均选择最高验证分。几何分为各训练标准差除以其与对应 MAE 之和，再对坐标、尺寸和距离取平均，各轴标准差先平均。两组均封存最佳轮之后才评测测试图。报告同时给出池化分数和 10,000 次建筑配对重采样的等权差异。单个配对随机种子不足以证明跨种子优势。

推理时在同一批遮蔽样本上关闭消息传递、打乱剩余关系记录、遮蔽被测节点全部自身输入、去掉全图文本通道，并额外置乱边起点。重连时拒绝自环和被遮蔽的端点对。描述库保持固定。消融衡量当前检查点的依赖程度。

## 复现

使用 Python 3.12 和支持 BF16 的 CUDA 卡，在单独环境安装 requirements-static-map.txt。下载命令保留 hf 本地版本元数据。

```bash
hf download chandar-lab/NeoBERT --revision 5424c8efeea6491b151d62dee55a752165407430 --local-dir models/NeoBERT
hf download knowledgator/EdgeCoder-31M --revision 7ca6725c36d460acb68df262e6b3aecb5dea4abe --local-dir models/EdgeCoder-31M
export PYTHON=$(command -v python)
scripts/train_static_map.sh "$OUT" "$MAPS" "$ZIP"
```

在项目根目录的 tmux 会话执行。OUT 指独立实验目录，MAPS 为带 train 和 reference_only 两个目录的原转换根，ZIP 为工作区中新的归档文件路径。按工作区规则同时在独立窗口运行回执，使用 run.pid 中的 PID 监控各阶段退出文件。已有成功标记的阶段会跳过。更改版本、数据或配置时使用新目录。项目现有 .model 环境的依赖覆盖安装在 OUT/deps，加载 NeoBERT 时只使用 xFormers 的 SwiGLU，不调用 xFormers FlashAttention。脚本中的版本检查豁免只用于此导入。

结果见 comparison.md、comparison.json 和 outputs 下每个模型的 config.json、history.json、best.pt、encoder_only.pt、test.json、export.json、embeddings。精简 ZIP 包含两套结果、缓存、处理后的图和复现代码，权重、原图和逐节点导出在服务器保留。

```python
from pathlib import Path
from cognitive_vln.static_map.data import read_graph
from cognitive_vln.static_map.experiment import infer

graph = read_graph(Path(map_path), scene_id, split)
node_ids, z = infer(Path(encoder_only_path), graph, Path("models"), "cuda")
assert z.shape == (len(node_ids), 1024)
```
