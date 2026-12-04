# 室内物品词库：跨数据集统计与固定 YOLOE 标注

## 数据来源与口径

词表以独立、可定位的物体为单位，不包含房间用途、墙、楼层、门洞、楼梯、
建筑材质或左/右等相对关系。这些由 GPT 区域语义和几何通行模块表示。
先由 105 类扩展到 289 类，再归并为 212 类，当前进一步归并为 187 类。
所有 289 个旧提示词均有归并结果；同时补充独立数据中的遗漏物品及语言变体。
原始图像尺寸和检测阈值不变。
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
CSV 记录历史 212 类的来源统计，不能当作 187 类的检测结果。
实际词表唯一来源为 `cognitive_vln/v2/object_vocabulary.py` 的 `BASE_OBJECTS`，
可以通过 `mapping.detector_classes` 显式覆盖。
## 粗粒度类别与别名

只给 YOLOE 一个稳定的类别名，不根据物品所在区域或推测的具体用途细分。
例如 kitchen cabinet / bathroom cabinet / display cabinet 都归为 cabinet；
mailbox / guitar case / storage box / toolbox 归为 box；
coffee table / dining table / side table 归为 table；
armchair / office chair / rocking chair 归为 chair。
保留明确不同、具有导航价值的物品，例如 tissue box、toilet、pool table、piano、
fire extinguisher。不把具有不同空间位置的同类物品合并。
614 个显式语言别名以及单复数规范化只用于归并和检索，不是额外 detector prompt，
也不是证明某个 box 就是 mailbox 的实例属性。原始指令保持不变，GPT 不补写
具体子类；不确定实例仍标记不确定。

### 词汇覆盖结果

基于相同的训练数据和旧词库的统计口径，按完整短语、单复数和别名匹配，
最长匹配优先；为避免把动作当成物品，裸 stand 只在明确名词前缀后计入，
裸 bath 不计（常表示卫生间）；两套词库均使用这一限制。逐条指令或对话去重。
这是词汇级覆盖，不是图像检测召回率，不是指令中每个物体的覆盖率，更不等于
导航成功率。很多经典 VLN 指令只涉及区域和结构而不提及独立物品。
部分词仍存在语义歧义，需要真实图像及标注验证。

| 训练数据 | 旧289类，至少匹配一类 | 新212类，至少匹配一类 | 新增覆盖指令 |
|---|---:|---:|---:|
| R2R-CE | 7,073 / 10,819 | 7,216 / 10,819 | 143 |
| RxR English | 23,995 / 26,464 | 24,204 / 26,464 | 209 |
| REVERIE | 9,526 / 10,466 | 9,747 / 10,466 | 221 |
| CVDN | 1,263 / 1,299 | 1,270 / 1,299 | 7 |

四个训练集合均未出现旧词表有匹配而新词表无匹配的指令。
反向检查 ScanNet 原始类别表（粗略按 nyu40class 排除 wall、floor、ceiling、
door、window、otherstructure 和 person），保留 526 个条目、32,728 个标注计数。
对 raw_category 或 category 做精确词汇归并：旧 217 条 / 28,099 计数，新
286 条 / 30,353 计数；按计数加权词汇覆盖由 85.86% 升至 92.74%，
原始条目覆盖由 41.25% 升至 54.37%。此分母含 object、otherprop 等含混标签，
不能证明每个未匹配条目都应新增为可见类别，也不能证明实际图像召回率。

独立类别映射中有词汇支持的粗类别数：ScanNet 146、ADE20K 62、LVIS 148、
HM3DSem 178（相互重叠）。训练指令和独立标注类别表合计支持新词库 203/212 类；
其余是保留的通用室内补充词，并非数据集完整物体清单。
各来源之 count 单位不同，不能相加。ScanNet 按归并到一个类别的原始行累加 count；
ADE20K/LVIS 归并多个源类时累加各源类图像数，不是去重图像数；
HM3D 列为匹配到的不同 normalized label 数。CSV 中 previous_289_prompts_normalized
列保存旧的提示词到新的归并结果。

### 187 类版本：语言覆盖零损失

新版本仅改变匹配词形对应的输出类别。原 212 类和别名构建的 1,608 个
词形完整保留，最长短语优先、歧义限制、分词及单复数处理均不变。
因此对任意相同文本，是否至少命中一个物品的结果严格不变；
前表的 212 类覆盖数量同样适用于 187 类（不是重新实测图像召回率）。
本地已有 R2R/RxR 全划分汇总物品清单中的 35 大型、26 中型、62 小型类
也均保持可匹配。未使用验证或测试指令增加检测词。

例如 crib → bed、stool → chair、chandelier → ceiling light、backpack → bag。
完整映射在 `COARSE_GROUPS` 中；旧词形在 `LEGACY_KNOWN_OBJECTS` 中。
`python scripts/audit_object_vocabulary.py` 验证键集合。
可指定原始训练文件重跑逐指令覆盖，例如：

```bash
python scripts/audit_object_vocabulary.py --r2r /data/train.json.gz \
  --rxr /data/rxr_train_guide.jsonl.gz --reverie /data/REVERIE_train.json \
  --cvdn /data/train_cvdn.json
```

## 历史 212 类词库组成

| 物品分组 | 数量 |
|---|---:|
| furniture | 14 |
| electronics_lighting | 29 |
| kitchen_appliances | 18 |
| kitchen_objects | 30 |
| bathroom | 23 |
| cleaning_laundry | 11 |
| decoration | 19 |
| textiles_personal | 17 |
| recreation_tools | 36 |
| stationery | 10 |
| fixtures | 5 |
| 合计 | 212 |

这些为物品语义类别分组而非真实尺寸分组；每个物体仍独立定位。rug 指独立
可辨认的地毯或地垫，不包括铺设地毯、地面与材质。水域/玻璃危险提示词独立。
该历史版本没有修改几何、相机 FOV、RGB-D 关联或实例融合阈值、STOP 与底层控制；
离线检测仍使用 648 设置、conf .20、max_det 45。词汇归并后的实际推理精度/延迟
需在相同采集日志上对照验证。当前 187 类版本同时修改物品实例融合和可靠度分级，详见 [物品识别质量](object_detection_quality.md)。

## 运行与隔离

默认 `mapping.detector_expand_observed_cues=false`：固定基础词表在所有场景
按相同顺序实际交给 YOLOE Text Prompt。不从 GPT cues、room_features、任务文字
或官方语义标注增加类别。GPT 的在线 cues 仍可供采集任务导航，默认不能成为独立
物体实例。固定模式下仅 YOLOE 的真实输出建立物体记录；GPT 仍负责全局区域命名、
已有物体的证据确认/拒绝/不确定状态、属性、导航角色和关系，不能再添加或重命名
物体实例或补充细分标签。无法识别的物体宁可缺失或不确定，不由 GPT 猜测类别。
区域功能始终由 GPT 视觉判断，不从词表反推固定的房间类型。

`mapping.detector_expand_observed_cues=true` 显式恢复历史混合模式用于消融；
`--no-detector` 或原来的 PF detector 不宣称由固定 Text Prompt 独占标签。
地图 source 保存 `object_candidate_classes`、`object_prompt_classes`、
`object_prompt_policy`、`object_label_source`。旧冻结图不被改写。
要用新词库重新标注旧采集，运行：

```bash
.sim/bin/python -m cognitive_vln.cli rebuild-map \
  --capture /path/to/original/capture \
  --output artifacts/yoloe_coarse_187
```

`rebuild-map` 复用原始采集与姿态，仅在已有位姿以原 detector RGB 设置重新检测
和构建新图，并重新执行既有 GPT 区域与对象审核流程；不会覆盖原有冻结地图。
`replay-objects` 默认保留归档提示词及原地图的融合版本，用于分辨率隔离实验；显式使用 `--current-vocabulary` 切换当前固定词库、融合及可靠度策略，不再是纯分辨率消融。
建议在同一原始场景和 capture 上，对照物品精确率、可定位实例召回、重复实例、
误标类别、检测时间、SR/SPL。词表较大不保证提升检测性能。

