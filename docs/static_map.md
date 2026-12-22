# StaticMap-512-v6

唯一配置为 [static_map_indexed.json](../configs/static_map_indexed.json)。离线训练使用完整地图和冻结 NeoBERT 特征。当前阶段验证保真与按索引访问，不学习压缩预算、指令读取、历史建模或动作决策。

## 运行

使用[官方地图完整转换](official_training_map.md)生成的 90 栋完整地图。从转换地图重建 V6 输入并重新提取冻结文本。下方 maps 对应 artifacts/mp3d_reconverted。

安装 requirements-static-map.txt 中的依赖。已有 prepared 缓存时直接训练。如需从官方转换图重建缓存，再安装 requirements-static-map-text.txt 并执行前两步。模型放在 models/NeoBERT，保留 Hugging Face 下载元数据，版本见 text.py。

```bash
python -m cognitive_vln.static_map prepare --maps maps --out prepared
python -m cognitive_vln.static_map cache-text --prepared prepared --models models
PREPARED=prepared OUT=runs/static_map_flat bash scripts/train_static_map_indexed.sh --train-only
PREPARED=prepared OUT=runs/static_map_flat bash scripts/train_static_map_indexed.sh --export-only
```

maps 下使用 train、reference_only/val_unseen、reference_only/test 各自的 manifest.json 与逐建筑 map.json。划分固定为 61、11、18 栋。只在训练集拟合词表、归一化和类别权重。检查节点 ID、文本与缓存行对齐。--train-only 在选轮后停止，--export-only 校验全部轮次并加载选中权重导出。中断续训使用 --resume。恢复时检查配置、代码和数据版本。文件版本依赖属性和已有来源声明，不能证明文件内容未被改写。

## 表示和监督

### 一栋建筑共用一张节点表

物体、几何点、接近点和门户各占一行。原始地图保留在建图侧，小模型不建立区域行，也不输入房间名、归属、区域层级、区域间连接和几何点的跨区角色。每个节点输入冻结文本、类别无关的数值和有效位、节点类型及离散属性。原地图的高层节点角色进入相应几何点，原有高层边核对方向、逐段路径及长度后加入消息传递。语义先验沿用训练建筑拟合的每类至多四个文本中心，仅用于生成物体行的输入特征。前向不接收标签、计数答案或导航指令。

六组相同结构的层依次更新一张表，每组参数独立。

1. **沿地图关系传递。** 八头 TransformerConv 使用原始物理边、物体锚点、接近点关联、门户与几何点之间的连接和高层关系。保留物理边方向，其余普通关系包含带类型的反向消息。高层边保留方向、长度、底层边数与最小净空，去掉原事件标志。高层连接和注意力不增加实际可走边。
2. **全图自注意力。** 同一栋楼的所有节点在每个头内共同归一化。任意两行可以直接交互，跨楼注意力禁止。使用预归一化、每头 Q/K 归一化、根据米制坐标学习的三维旋转位置编码、缩放残差和 512→2048→512 前馈层。缺失的坐标分量置零，节点输入仍带有效位。大图用激活重算和 PyTorch 融合注意力控制显存，计算量随节点数平方增长，不裁掉远处节点。

交替注意力参考 [VGGT，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf) 和[官方聚合器](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/aggregator.py)。原工作交替处理帧内和多帧图像，表 5 的消融对象是三维重建。本项目自行实现图关系和整栋楼自注意力的交替计算，改用按地图节点学习的三维位置投影，保留原项目训练数据、损失和评测协议，从头训练。

### 读取与对照

最终导出一张 N × 512 的节点表。训练时从节点表示还原物体类别、类型、文本、属性、几何和有效位，从节点对预测边类型、相对位置、连接及物体接近点。所有区域专属监督和同房间负例均移除。诊断头不进入导航。

[导航 U2](map_point_policy.md) 冻结此表。主查询的每一轮和每一个候选点都直接注意整栋楼的全部节点。历史 [V5 / U1](../reports/navigation/static/v5/说明.md) 将区域向量和物体向量放入同一张表，仍使用区域引导查询。两版的静态目标、输入和在线参数量均有变化，不用总损失比较版本优劣。最终比较固定的 1,839 条未见建筑指令的闭环成功率。

## 记忆契约

- decision_flags、decision_edges 和 decision_features 存储高层节点角色、有向端点和边特征，与原始边分开保存。
- 对保留的节点和关系，精确保存其节点 ID、类型、数值、有效位、关系及其特征。坐标为 Habitat 原场景坐标，Y 向上，XZ 水平。长度为米，面积为平方米，楼层为编号，方向为单位向量。数值按输入图 FP32 保存，缺失看有效位，位置来源见 origins。
- 标签、属性、来源和文本在 records 归档。读取诊断头时不提供这些答案字段。原始照片、完整网格及未转换的源字段只在源数据归档。当前不支持额外 elevation_connectors 或任意自建图格式。
- object_approach_index 的两行分别指向物体和接近点。节点类型和每类边两端的类型在载入时核验。

```python
from cognitive_vln.static_map.memory import load_memory
m = load_memory(path, expected={"scene": scene})
records = m.get_node_records(node_ids)
approaches = m.get_object_approaches(object_ids)
```

## 验收

CUDA 验证、导出和独立重编码使用确定性归约，避免 BF16 放大图消息聚合的顺序差异。训练梯度计算沿用原设置。启动脚本在首次 CUDA 运算前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。独立程序也应在启动前设置该变量，已有 `:16:8` 可以保留。编码后会恢复进程级设置，避免在同一进程内并发切换训练和推理。

seed_173/neobert 下保存 history.json、last.pt、best_preservation.pt、encoder_only.pt 和 diagnostic_heads.pt。逐建筑查看 evaluation_*.json、field_coverage.json、index_validation.json 和 memory_access_report.json。export_manifest.json 单列向量及其余存储开销。memories 下每栋一个文件。旧格式拒绝加载。parameters.json 单列编码器注册参数、其中可训练的参数、诊断头及共享的冻结文本骨干。export_manifest.json 按建筑记录独立编码时间和相对常驻模型的增量峰值分配。该时间包括构造输入、前向与返回 CPU，排除写盘和二次验证。

用 python -m pytest -q tests/test_static_map_indexed.py 运行合成图回归。该测试使用模拟文本，无法证明真实地图精度或下游导航收益。

## 训练采样与保真报告

目标与评测协议分别为 static-map-flat-targets-v1 和 static_map_flat_clean_v1。图协议为 flat-static-mp3d-v7。每栋建筑保留独立的静态评测候选。训练按基础种子加轮次乘训练建筑数再加清单序号重新抽样，边预算为 1024，超预算时按关系类型预留名额，再从余下边随机补足。

报告节点分类、定位误差、物体尺寸、边分类、随机和距离匹配的连接检索、实例接近点检索。不存在区域向量，因此区域物体清单、区域间跳数等历史指标不适用。只按验证集总损失选轮，完成后再评测保留测试建筑。
