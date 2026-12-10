# 室内物品词库：跨数据集统计与固定 YOLOE 标注

## 数据来源与口径

词表以独立、可定位的物体为单位，不包含房间用途、墙、楼层、门洞、楼梯、
建筑材质或左/右等相对关系。这些由 GPT 区域语义和几何通行模块表示。
先由 105 类扩展到 289 类，再归并为 212 类，曾归并为 187 类；曾使用含非官方补充词的 247 类词表；随后严格使用 233 个官方名称；本次扩展为 240 个核对过的名称。
所有 289 个旧提示词均有归并结果；同时补充独立数据中的遗漏物品及语言变体。
原始图像尺寸和检测阈值不变。
历史训练指令统计用于导出词表，当前扩展同时查看了全库描述性覆盖诊断；不使用测试地图的官方房间标签或实例真值，也不按当前导航任务调整提示词。公开类别映射是独立数据集的全局类别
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
CSV 记录历史 212 类的来源统计，不能当作新词库的图像检测结果。
实际词表唯一来源为 `cognitive_vln/mapping/object_vocabulary.py` 的 `BASE_OBJECTS`，
可以通过 `mapping.detector_classes` 选择已经核对的官方室内物体子集，不允许增加未经核对的提示词。
## 当前 240 类：全部提示词来自 YOLO 官方参考表

严格使用 [YOLOE RAM 词表](https://github.com/THU-MIG/yoloe/blob/main/tools/ram_tag_list.txt)、
[Ultralytics LVIS](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml)、
[Ultralytics COCO](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)。
从历史 247 类保留其中 218 个官方词，删除 29 个未在上述表中找到的词，
增加 15 个与室内任务相关的官方原名，形成历史 233 类；本次再新增 7 个核对的补充物体，当前 240 类，官方表成员检查 100% 通过。
LVIS 中斜杠分隔的官方同义名称也计入。Matterport3D 原始类和自定义补充词不再作为检测提示词。
这些名称是开放词汇模型的参考词，并非 YOLOE-26s Text Prompt 的封闭类别集合，
也不保证识别准确率。

例如 stool、bar stool、armchair、coffee table、dining table、chandelier、mailbox 保持独立。
tissue box 使用 facial tissue holder，blinds 使用 blind；咖啡研磨机可找 grinder 候选，
但 grinder 不证明其用途是研磨咖啡。独立 rug 通过 runner carpet、mat、bath mat、doormat 查找，
不新增泛化 carpet、floor 或墙壁等结构提示。找不到合适官方标签（如 air fryer、doorbell）的
请求仅保留语言词形，不进入检测提示词，也不宣称该物品已被视觉识别。
粗细类别关系仅用于检索候选，不写回检测实体，不强制把凳子合并为椅子。

旧 1,608 个语言词形完整保留，当前 1,662 个；其中 1,576 个旧词形有官方精确或家族候选。
逐类来源、等义名称替换、检索父类与官方表 blob 标识在
`cognitive_vln/mapping/official_object_terms.py` 中，可用 `python scripts/audit_object_vocabulary.py` 审计。
随地图保存 `object_prompt_reference_audit`，non_official_count 必须为 0。
显式配置的类别和可选视觉 cues 扩展、在线 Text Prompt 均不得引入未核对的提示词。
历史归档复现实验仍可保留当时的提示词；安全/危险区域检测维持独立通道。
模型、分辨率、阈值和实例融合策略不变。

### 核心与完整词表分层

在不删除任何原 233 个官方类别的前提下，新增 7 个补充类并将 8 个既有补充类提升为核心，划分 core 45 类、
余下 detail 195 类、总表 full 240 类（默认）。显式核心细分类别继承核心审核优先级但保留具体标签，见 core_landmarks.md。`mapping.detector_vocabulary_tier` 可选择独立检测口径；
core 不是区域词表，厨房、卫生间等区域仍由 GPT 标注。详见 [核心地标排名和运行方法](core_landmarks.md)。
当前各模式独立运行，不自动叠加两次检测，便于隔离词表规模影响。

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

### 历史 187 类消融与当前覆盖回归

历史 187 类版本仅改变匹配词形对应的输出类别。原 212 类和别名构建的 1,608 个
词形完整保留，最长短语优先、歧义限制、分词及单复数处理均不变。
因此对任意相同文本，是否至少命中一个物品的结果严格不变；
前表的 212 类覆盖数量同样适用于 187 类（不是重新实测图像召回率）。
既有 R2R/RxR 汇总物品清单按语言词形核对：大型 35/35、中型 26/26、小型 60/62；
当前按官方提示词的精确/家族候选核对：大型 35/35、中型 26/26、小型 59/62，合计 120/123。
门把手属建筑结构、stuff 含义模糊，doorbell 缺少适合的官方物品名。
未使用验证或测试指令增加检测词。

例如 crib → bed、stool → chair、chandelier → ceiling light、backpack → bag。
完整映射在 `COARSE_GROUPS` 中；旧词形在 `LEGACY_KNOWN_OBJECTS` 中。
当前语言词表保留所有旧键并新增 54 个词形；脚本验证旧键是新键的子集。
旧覆盖率是语言词形命中的下限，不代表官方检测词支持率。脚本另统计指令级官方精确命中
及精确/家族候选命中；原始训练文件未重跑时不报告这两项新的精确百分比。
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
需在相同采集日志上对照验证。历史 187 类版本引入的物品实例融合和可靠度分级在当前版本保持，详见 [物品识别质量](object_detection_quality.md)。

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
  --output artifacts/yoloe_official_240
```

`rebuild-map` 复用原始采集与姿态，仅在已有位姿以原 detector RGB 设置重新检测
和构建新图，并重新执行既有 GPT 区域与对象审核流程；不会覆盖原有冻结地图。
`replay-objects` 默认采用 SAM 3.1、Core 45 类提示词和当前融合及可靠度策略；可指定 `--vocabulary-tier full` 比较完整 240 类。历史纯分辨率隔离实验需明确指定 `--detector-backend yoloe` 且不传 `--current-vocabulary`，以保留归档提示词与原图融合版本。
建议在同一原始场景和 capture 上，对照物品精确率、可定位实例召回、重复实例、
误标类别、检测时间、SR/SPL。词表较大不保证提升检测性能。


