# 高频大型地标与分层官方 YOLOE 词表

## 选择依据

原 37 类依据历史训练集物品类别命中计数（`docs/object_vocabulary_stats.csv`）选择。最新扩展以 R2R-CE 训练指令频率及独立导航价值为依据，并对已查看的全库词汇覆盖做描述性诊断，不把诊断视为未见过的独立评测。运行时不使用当前任务文本或场景 GT 选词。
R2R-CE train 10,819、RxR English train 26,464、REVERIE train 10,466；CVDN 1,299 段训练对话只作为辅助。
R2R-CE 和 RxR-CE 在 [GroundingVLN (2026)](https://arxiv.org/abs/2609.18581) 中仍为主要评测基准，REVERIE-CE 与 NavRAG-CE 在 [D3D-VLP (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_D3D-VLP_Dynamic_3D_Vision-Language-Planning_Model_for_Embodied_Grounding_and_Navigation_CVPR_2026_paper.pdf) 中仍使用。
[SOON](https://scenario-oriented-object-navigation.github.io/) 与 [NavRAG (ACL 2025)](https://aclanthology.org/2025.findings-acl.442/) 本次没有取得完整训练文本，不纳入数值排名。
离散 R2R 与 R2R-CE 来源重叠，因此不重复加权。

排名 = 各物品家族在 R2R-CE、RxR 英文、REVERIE 三个训练集中的指令提及率的算术平均。
每条指令对某家族最多计一次，但可能同时提及多个家族。统计家族历史上已把一些同义/子类词归并，
例如 table 包含 coffee table/dining table；不能据此推断各细标签个体的出现次数或识别精度。
历史按大型独立家居物体、固定设备和洁具、独立视觉参照物选择 31 个家族，实际选择 37 个官方提示词。
画、镜子、灯、植物虽不一定大型，但指令高频、具有空间参照价值。补充 R2R-CE 训练集前 30 名中未入选的 sign、vase、flowers（官方提示词 flower），使前 30 家族全部覆盖；pillow/towel 等小物仍不进入核心层；
pool table 虽排名较低但易成为独立大型地标，故保留。
区域名 kitchen / bathroom / bedroom / living room 等仍由 GPT 标注，不是检测提示词。
sink/toilet/bathtub/shower/stove 等仅指真实可见物体或物理设备，不推断房间类别。
墙、地面、楼梯、门洞等交给几何及区域模块；保持独立安全检测。

## 优先级表（家族频率，非细分类别频率）

| 历史总排名 | 物品家族 | R2R-CE | RxR English | REVERIE | CVDN（辅助） | 三库均值 | 核心官方检测词 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | table | 17.38% | 40.11% | 10.82% | 19.63% | 22.77% | table, coffee table, dining table |
| 2 | chair | 13.82% | 36.28% | 12.93% | 14.09% | 21.01% | chair, armchair |
| 3 | sofa | 8.62% | 27.24% | 4.11% | 13.86% | 13.33% | sofa |
| 4 | picture | 5.34% | 18.68% | 14.81% | 9.93% | 12.94% | picture |
| 5 | bed | 9.13% | 22.52% | 4.50% | 14.55% | 12.05% | bed |
| 6 | sink | 5.80% | 13.64% | 12.76% | 6.62% | 10.73% | sink |
| 7 | cabinet | 2.20% | 14.26% | 8.63% | 6.54% | 8.36% | cabinet |
| 8 | mirror | 2.50% | 10.31% | 5.45% | 2.69% | 6.09% | mirror |
| 9 | counter | 4.33% | 6.20% | 6.01% | 3.00% | 5.51% | counter |
| 10 | plant | 2.00% | 8.05% | 3.88% | 4.16% | 4.64% | plant |
| 11 | shelf | 1.87% | 5.49% | 6.00% | 3.23% | 4.45% | shelf, bookshelf |
| 12 | television | 1.79% | 6.88% | 3.36% | 5.77% | 4.01% | television |
| 13 | lamp | 0.91% | 6.34% | 4.77% | 5.23% | 4.00% | lamp |
| 14 | rug | 3.81% | 6.18% | 0.84% | 4.70% | 3.61% | runner carpet, mat |
| 15 | toilet | 0.92% | 5.80% | 3.95% | 5.47% | 3.56% | toilet |
| 16 | fireplace | 3.51% | 3.95% | 3.04% | 6.70% | 3.50% | fireplace |
| 17 | bathtub | 1.88% | 5.73% | 1.96% | 1.46% | 3.19% | bathtub |
| 18 | desk | 2.90% | 3.70% | 2.45% | 4.85% | 3.01% | desk |
| 20 | curtain | 0.30% | 5.30% | 1.48% | 0.77% | 2.36% | curtain |
| 21 | stool | 1.24% | 3.38% | 1.73% | 6.62% | 2.12% | stool, bar stool |
| 23 | vase | 0.85% | 2.94% | 2.08% | 3.85% | 1.96% | vase |
| 24 | shower | 1.09% | 3.34% | 1.20% | 0.62% | 1.88% | shower |
| 25 | stove | 0.78% | 2.97% | 0.90% | 1.39% | 1.55% | stove |
| 26 | bench | 1.60% | 2.20% | 0.77% | 1.08% | 1.52% | bench |
| 27 | refrigerator | 1.80% | 2.52% | 0.24% | 3.46% | 1.52% | refrigerator |
| 28 | sculpture | 1.08% | 2.25% | 0.80% | 3.54% | 1.38% | sculpture |
| 29 | flowers | 0.60% | 1.57% | 1.76% | 1.31% | 1.31% | flower |
| 30 | washing machine | 0.68% | 1.73% | 1.50% | 0.77% | 1.30% | washing machine |
| 31 | piano | 1.14% | 2.12% | 0.58% | 1.92% | 1.28% | piano |
| 38 | sign | 1.33% | 0.66% | 0.32% | 2.00% | 0.77% | sign |
| 40 | pool table | 0.97% | 1.25% | 0.08% | 3.00% | 0.76% | pool table |

## 历史 37 类小表命中量（不是逐指令覆盖率）

| 数据集 | 入选家族指令命中计数之和 | 历史 212 家族命中计数之和 | 占比 |
|---|---:|---:|---:|
| R2R-CE | 11,053 | 12,232 | 90.36% |
| RxR English | 72,401 | 81,531 | 88.80% |
| REVERIE | 12,945 | 17,577 | 73.65% |
| CVDN | 2,115 | 2,738 | 77.25% |

按类别求和可能重复计入同一条指令，也不能表示 37 个实际检测类别的图像召回。
可用原始训练注释另跑 `scripts/audit_object_vocabulary.py --tier core --r2r ... --rxr ... --reverie ...` 获得逐指令精确或家族候选覆盖。
完整频率排名及选词统计可复现：

```bash
python scripts/rank_core_landmarks.py --output /tmp/core_landmark_rank.json
```

## 最新扩展：45 个核心提示词、195 个补充提示词

- 原 37 个核心提示词保留，从旧补充层提升 8 个独立地标：oven、clock、chandelier、table tennis table、fountain、treadmill、fire extinguisher、water cooler。
- 新增 7 个在相同 RAM/LVIS 参考表核对的补充物体：locker、christmas tree、urn、tapestry、hammock、easel、unicycle。clothes dryer 暂无核对过的官方提示词，仍只做语言候选；不当作 washing machine。
- 补充 bookshelves → bookshelf、hutch/china hutch → cabinet、plaque → sign、storage locker → locker 的语言映射，排除 locker room/area 的区域表述。
- `CORE_REVIEW_SUBTYPES` 显式列出 14 种独立细分类别继承核心的证据审核与几何保护优先级。它们仍是原始具体标签；不把家族检索关系当作实例同一性，不增加 core-only 检测提示词或额外高层图节点规则。核心正确率/召回率目标各 95% 以上；补充层优先保证类别可靠，允许漏标。
- 当前训练、验证和测试的 16,844 条 R2R-CE 指令中，使用同一扩展语言解析器提取到物体类别的有 11,175 条。按现有语义候选检索关系统计如下。它不是图像识别或导航成功率，也不能排除解析器仍遗漏未知词。

| 词表 | 完全覆盖 | 部分覆盖 | 未覆盖 |
| --- | ---: | ---: | ---: |
| 历史 core 37 | 9306 (83.28%) | 1299 (11.62%) | 570 (5.10%) |
| 新 core 45 | 9722 (87.00%) | 1038 (9.29%) | 415 (3.71%) |
| 历史 full 233 | 10950 (97.99%) | 165 (1.48%) | 60 (0.54%) |
| 新 full 240 | 11108 (99.40%) | 65 (0.58%) | 2 (0.02%) |

## 扩展词表的三维建图审核适配

- 45 个核心提示词与 14 个显式细分类别均进入核心几何审核；7 个新增补充类别仍按正常补充层视觉审核，不设核心尺寸规则。
- 已有类别阈值不变。烤箱、乒乓球桌、跑步机、饮水机及大型家具细分类别检查实测水平长跨度、短跨度和垂直跨度；时钟、壁钟、画、灭火器只检查水平长跨度和垂直跨度。吊灯、喷泉也检查宽松的实测三维跨度下限（水平长跨度/深度/高度分别为 20/8/10 cm、20/8/8 cm），以识别明显过小的碎片。盆栽及台灯、壁灯仍不设固定尺寸下限，但参与核心视觉审核及体素包含冲突筛查。
- 对设有水平厚度下限的类别，按最终类别检查修复、融合后的实测表面。即使只有单张照片或没有相机位置，也会检查。至少需要 48 个 2.5 cm 实测体素。在水平面做 PCA，取两个主轴各自第 5 至第 95 百分位跨度的较小值作为观测厚度。若厚度加 1.25 cm 仍低于该类别下限（如床 30 cm、沙发 20 cm），直接剔除，不因厚度问题追加模型复核。只拍到正面的真实物体也可能被剔除。
- 单点地标、体素不足或没有厚度下限的类别不按厚度删除。其他尺寸异常仍仅在至少两个独立采集位置时作为复核提示。最终地图在区域与节点绑定前再次检查，以覆盖改类及恢复三维表面的实例。
- 新增明确的单向主体归并关系，例如可信的乒乓球桌吸收被误标为普通桌子的局部、可信办公椅吸收普通椅子局部。沿用 95% 实测体素包含、可信主体、独立残余观测及多主体冲突保护等原有条件；不因相似词义、近邻或包围盒包含直接归并。反向不自动删除具体类型，不把烤箱并入橱柜，也不把独立台灯、盆栽、时钟降成附属物。其他不确定跨类关系进入原有复核分支。
- 原始掩膜与实测主体几何仍保留。实例审核在 `core_geometry_review.thickness_rejections` 记录删除依据。最终地图阶段的剔除记录在 `semantic_observation_audit.excluded_review_entities`。不改变全局检测、融合、障碍物及导航阈值。

## 分层配置与实验

| 模式 | 实际 YOLO 提示词 | 用途 |
|---|---:|---|
| full（默认） | 240 | 原完整标注，保留所有识别范围 |
| core | 45 | 优先验证高频、显著导航地标 |
| detail | 195 | 核心外的补充类别，独立消融；不建议单独作完整地图 |

core 和 detail 无交集，两者并集恰好等于当前 240 类，均通过官方词表白名单检查。
在 `configs/main.json` 的 mapping 中设置 `detector_vocabulary_tier`；
历史完整建图默认 full；当前 SAM-only 物品层重放默认 core，可显式指定 full 对照完整词表。在同一采集日志的 object-only replay 上使用：

```bash
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map /path/to/baseline/map.json --capture /path/to/capture \
  --current-vocabulary --vocabulary-tier core \
  --output artifacts/core45
```

同样的命令换 `--vocabulary-tier full`，使用不同输出目录即可比较。
`rebuild-map --vocabulary-tier core` 也可选择新小表重新建图，保持原始采集设置。
replay 会保留基线中已 GPT 确认的实体；对照原始新检测日志才能公平比较检测效果。
模式、核心/细节活跃类别及完整词库数量写入地图 source.object_prompt_reference_audit。
暂不自动对每张图运行两次 YOLO，以免未经验证改变同帧去重、置信度及融合；
先对照同场景 45/240 类的 precision、recall、定位实体数及推理耗时。
当前物品层由 SAM 识别，区域仍由 GPT 负责，物品复核仅调用有限次数 GPT；区域不作为类别的硬性约束。
