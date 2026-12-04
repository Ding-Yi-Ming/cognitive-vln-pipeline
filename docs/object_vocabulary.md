# 室内物品词库：跨数据集统计与固定 YOLOE 标注

## 数据来源与口径

词表以独立、可定位的物体为单位，不包含房间用途、墙、楼层、门洞、楼梯、
建筑材质或左/右等相对关系。这些由 GPT 区域语义和几何通行模块表示。
沿用原 105 个基础提示词，扩充至 289 个，原始图像尺寸和检测阈值不变。
训练指令只用于描述性词汇覆盖统计；没有使用 VLN val/test 指令、测试地图
的官方房间标签或实例真值来生成词表。公开类别映射是独立数据集的全局类别
表，不是当前场景的物品清单。

| 数据源 | 本次实测规模 | 统计口径 |
|---|---:|---|
| [R2R-CE v1-3](https://jacobkrantz.github.io/vlnce/data) | 10,819 | train 指令 |
| [RxR](https://github.com/google-research-datasets/RxR) | 26,464 | train guide，en-US/en-IN |
| [REVERIE](https://github.com/YuankaiQi/REVERIE/blob/master/tasks/REVERIE/data/REVERIE_train.json) | 10,466 | train instructions（不重复计算 instructions_l） |
| [CVDN](https://github.com/mmurray/cvdn) | 1,299 | train dialogue，每段合并 target 与对话消息 |
| [ScanNet](https://github.com/facebookresearch/votenet/blob/main/scannet/meta_data/scannetv2-labels.combined.tsv) | 607 raw rows / 550 normalized labels / 48,698 count sum | 原始类别映射 count，包括结构和通用类别 |
| [HM3DSem](https://aihabitat.org/datasets/hm3d-semantics/) / [公开映射](https://github.com/facebookresearch/habitat-sim/blob/main/data/hm3d_semantics/hm3dsem_category_mappings.tsv) | 2,367 raw rows / 1,623 unique normalized strings | 只统计类别出现，不是实例数量；论文报告 1,625 category tags、142,646 instances |
| [ADE20K](https://github.com/CSAILVision/sceneparsing/blob/master/objectInfo150.txt) | 150 | objectInfo150 的 Train image count |
| [LVIS v1](https://github.com/facebookresearch/detectron2/tree/main/detectron2/data/datasets) | 1,203 | lvis_v1_categories.py 与 lvis_v1_category_image_count.py 的训练集类别图像数 |

对应的逐类别汇总见 [object_vocabulary_stats.csv](object_vocabulary_stats.csv)；
实际词表唯一来源为 `cognitive_vln/v2/object_vocabulary.py` 的 `BASE_OBJECTS`，
可以通过 `mapping.detector_classes` 显式覆盖。
语义属性/同义词词汇不作为额外检测类别；例如 couch 归为 sofa，fridge
归为 refrigerator，coffee maker 归为 coffee machine。普通和有视觉区分价值
的细类别（如 table、coffee table、dining table）仍有意保留。

### 词汇覆盖结果

按小写 token、完整短语、单复数和人工同义词匹配，最长匹配优先；逐条指令
或对话做类别去重。旧基线与新词表使用相同的规范化匹配规则，分别限制可匹配
类别集合。部分补充的广义词（picture、photo、artwork、clothing 等）只用于
词汇统计，不能证明材质、具体子类或可见实例。不能把这些比例理解为 YOLO
检测召回率、导航成功率、目标覆盖率或准确标注率。

| 训练数据 | 旧105类，至少匹配一类 | 新289类，至少匹配一类 | 提到至少一个新增类 |
|---|---:|---:|---:|
| R2R-CE | 6,639 / 10,819 | 7,073 / 10,819 | 1,153 |
| RxR English | 23,785 / 26,464 | 23,995 / 26,464 | 4,533 |
| REVERIE | 8,648 / 10,466 | 9,526 / 10,466 | 2,408 |
| CVDN | 1,218 / 1,299 | 1,263 / 1,299 | 235 |

覆盖在独立类别映射中有精确词汇支持的词库类别数：ScanNet 183、ADE20K 65、
LVIS 169、HM3DSem 234（相互重叠）。训练指令和上述独立类别表合并检查，
289 类中 275 类至少有一个词汇匹配证据；另 14 类是通用室内补充词而非从
数据集精确词频导出。未匹配不代表不存在。不同数据集的 count 指标不可相加。
ScanNet 原始行按归并到一个类别后汇总 count；ADE20K 与 LVIS 的多个原始类若
归并到同一类别，表中图像数是各源类别图像数相加，不是去重后的图像数。
HM3D 列是匹配到的不同 normalized label 数而非实物数量。

## 词库组成

| 物品分组 | 数量 |
|---|---:|
| furniture | 37 |
| electronics_lighting | 35 |
| kitchen_appliances | 19 |
| kitchen_objects | 38 |
| bathroom | 28 |
| cleaning_laundry | 16 |
| decoration | 35 |
| textiles_personal | 22 |
| recreation_tools | 39 |
| stationery | 14 |
| fixtures | 6 |
| 合计 | 289 |

这些是语义类别分组而非图像尺寸分组，每个物体仍独立定位。area rug、doormat、
bath mat 是可辨认独立物品；铺设地毯、地面和材质仍不作为普通物体。
水域/玻璃危险提示词仍完全独立。没有修改几何、相机 FOV、RGB-D 关联、
实例融合、导航候选或 STOP；离线检测仍为 648 设置、conf .20、max_det 45，
真实多类别推理精度和延迟需要用相同采集日志对照验证。

## 运行与隔离

默认 `mapping.detector_expand_observed_cues=false`：固定基础词表在所有场景
按相同顺序实际交给 YOLOE Text Prompt。不从 GPT cues、room_features、任务文字
或官方语义标注增加类别。GPT 的在线 cues 仍可供采集任务导航，默认不能成为独立
物体实例。固定模式下仅 YOLOE 的真实输出建立物体记录；GPT 仍负责全局区域命名、
已有物体的证据确认/拒绝/不确定状态、属性、导航角色和关系，不能再添加或重命名
物体实例。无法识别的物体宁可缺失或不确定，不由 GPT 猜测类别。
区域功能始终由 GPT 视觉判断，不从词表反推固定的房间类型。

`mapping.detector_expand_observed_cues=true` 显式恢复历史混合模式用于消融；
`--no-detector` 或原来的 PF detector 不宣称由固定 Text Prompt 独占标签。
地图 source 保存 `object_candidate_classes`、`object_prompt_classes`、
`object_prompt_policy`、`object_label_source`。旧冻结图不被改写。
要用新词库重新标注旧采集，运行：

```bash
.sim/bin/python -m cognitive_vln.cli rebuild-map \
  --capture /path/to/original/capture \
  --output artifacts/yoloe_fixed_289
```

`rebuild-map` 复用原始采集与姿态，仅在已有位姿以原 detector RGB 设置重新检测
和构建新图，并重新执行既有 GPT 区域与对象审核流程；不会覆盖原有冻结地图。
`replay-objects` 仍然是复用旧词表的分辨率隔离实验，不会自动切换到此词表。
建议在同一原始场景和 capture 上，对照物品精确率、可定位实例召回、重复实例、
误标类别、检测时间、SR/SPL。词表较大不保证提升检测性能。
