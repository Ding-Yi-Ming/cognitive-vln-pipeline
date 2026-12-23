# 静态地图与小模型导航实验

[从静态地图到导航决策](研究问题与证据.md) 汇总截至 D1 第 2 轮对照的历史实验、参考工作、问题和待验证方案。

[D1 继承与从零训练对照](v3-d1/) 按每轮完整的 1,839 条 Val Unseen 闭环结果选轮。继承组第 2 轮成功 1,067 条，从零组第 5 轮成功 1,022 条。[前六轮](v3-d1/前六轮对照.csv) 两组每轮的样本数和更新次数相同，[学习率与总预算](v3-d1/两组训练设置.json) 不同。两组最佳权重内的地图向量逐一相同。

[成败配对](v3-d1/成败配对.csv) 按两条轨迹首次出现不同决策的位置分组。[停止机会](v3-d1/停止机会.csv) 按实际是否进入目标范围统计，末次移动首选只检查落点距离。两张表按不同条件分组，不能相加。移动首选能进入范围也不保证下一步会停。

下面的主成绩使用同一组 1,839 条未见建筑验证指令。每轮用固定的 106 条子集选出 `best_rollout`，再评测全部指令。起点未接入也计入分母。选轮子集包含在全量结果里。各轮保留单步选轮对照，独立测试建筑只用于静态地图评测。

| 报告 | 主要变化 | 成功数 | 成功率 | SPL | nDTW | 代码 |
|---|---|---:|---:|---:|---:|---|
| [R0](r0/) | 多跳选点与独立 STOP | 697 | 37.90% | 34.57% | 57.02% | [6d2c623](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/6d2c6230ff9600595850240b01a180be106c3ef9) |
| [R1](r1/) | 候选点语义融合 | 697 | 37.90% | 34.01% | 57.02% | [1d2d357](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/1d2d357e23f138b040e05b3a156add784a9c520d) |
| [R2](r2/) | 偏离路线后的纠错采样 | 638 | 34.69% | 31.74% | 56.20% | [4f6f9fe](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/4f6f9fe4dfe352098bdeba9aae3b12640684d84e) |
| [R3](r3/) | 合成指令预训练与进度监督 | 672 | 36.54% | 32.93% | 56.76% | [18492e5](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/18492e5790dde6ec0743f293a885b8c97358a50a) |
| [R4](r4/) | 预测路径上的途经点 | 870 | 47.31% | 43.29% | 62.97% | [b7e2584](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/b7e2584f5f1fe8349e778d582ef450bee6473c34) |
| [R5](r5/) | 候选路径与指令排序 | 878 | 47.74% | 43.75% | 62.31% | [8cf7731](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/8cf7731916775a10f10d193130c884ae70d23a92) |
| [R6](r6/) | 高层决策图与 V3 区域编码 | 892 | 48.50% | 43.58% | 62.65% | [13b3130](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/13b31304cf6e86d7f8381bbb6c733014416781be) |
| [U2](flat/对照说明.md) | 无区域全图导航，精简策略 | 775 | 42.14% | 38.87% | 60.56% | [c045301](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/c045301e12d7fae78d12a4171c790b1fee9b6044) |
| [U3](region-slim/对照说明.md) | V3 分层地图，精简策略 | 873 | 47.47% | 43.45% | 62.94% | [6d31045](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/6d3104589ed97950de0de45679837c9e66e1b718) |
| [A1](v3-a1/对照说明.md) | 区域与几何中心联合预测路线 | 970 | 52.75% | 49.06% | 65.73% | [e85abf5](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/e85abf5ab224857c1e187262823662de8ec48847) |
| [A2](v3-a2/闭环对比.csv) | 主查询按区域和区域内部两级分配注意力 | 898 | 48.83% | 44.83% | 63.89% | [f8509bf](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/f8509bfe4c160552c6998bdd221ca5e093b941e0) |
| [A3](v3-a3/闭环对比.csv) | 用导航损失学习每个区域的 8 个概况 Token | 909 | 49.43% | 45.51% | 63.65% | [e8646b7](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/e8646b732ca86289422a8684e123b07381f4becd) |

[全量闭环与单步选轮对照](r6/闭环对比.csv) · [按轮判定记录](r6/series.json) · [配对错误分析](r6/配对错误分析.csv)

[U2 两种选轮结果](flat/闭环对比.csv)均选中第 4 轮。与 [R6](flat/r6/配对错误分析.csv) 相比，进入目标 3 米范围的指令从 994 条降至 853 条，成功数减少 117 条。在线参数从 3,432 万减至 2,503 万，单样本决策耗时中位数从 [46.19 毫秒](r6/report.json) 降至 [22.52 毫秒](flat/report.json)。两次测量分别有 168 和 126 个计时样本。U2 同时更改了地图、策略和训练方式。另见与 [R4](flat/r4/配对错误分析.csv) 和 [R5](flat/配对错误分析.csv) 的配对结果。

[U3 第 9 轮](region-slim/闭环对比.csv)与 [U2](region-slim/配对错误分析.csv) 相比多 110 条进入目标范围，净增 98 次成功（+5.33 个百分点）。选轮外 1,733 条从 729 次增至 817 次（+5.08 个百分点）。[单样本决策耗时中位数](region-slim/report.json)为 22.87 毫秒，共 135 个计时样本。单步选出的第 4 轮成功率为 48.23%。另见 [R4 对照](region-slim/r4/配对错误分析.csv)、[R6 对照](region-slim/r6/配对错误分析.csv)和[首步区域遮挡诊断](region-slim/区域读取诊断.csv)。

[A1 第 6 轮](v3-a1/闭环对比.csv)比 [U3](v3-a1/配对错误分析.csv) 净增 97 次成功（+5.27 个百分点），选轮外从 817 增至 911 次。参考路线至少 12 米时，成功数从 163 降至 156。另见[区域读取诊断](v3-a1/区域读取诊断.csv)和[路程分析](v3-a1/路程与目标距离.csv)。

[A2 第 10 轮](v3-a2/配对错误分析.csv)比 A1 少成功 72 次，少进入目标范围 58 次，进入后失败多 14 次。两组主权重均没有行程不足 3 米就主动停止的记录。[错配主查询区域](v3-a2/区域读取诊断.csv)后，首步命中率从 53.81% 升至 56.02%，该诊断只覆盖已对齐指令。A2 未达到保留门槛。

[A3 第 10 轮](v3-a3/配对错误分析.csv)比 A1 少进入目标范围 70 次，进入后失败少 9 次，净减 61 次成功。选轮外为 849/1,733。1,812 条对齐路线的[起点终点预测](v3-a3/区域读取诊断.csv)在原始概况、区域错配和仅用区域内均值时分别命中 43.93%、34.88% 和 43.87%。这项诊断只衡量起点预测。[耗时](v3-a3/耗时.csv)来自不同时间的共享 GPU。

## 更早的基线

- [早期实验说明](baselines/说明.md)与[成功率表](baselines/闭环成功率.csv)分别列出连续控制和图上执行结果。两种执行条件不同，不能直接归因于选点模型。
- [V1 多跳](baselines/MapPointPolicy-v1-results.md) · [一跳与独立停止](baselines/MapPointPolicy-hop-results.md) · [StaticMap512 与 LargeGRU](baselines/StaticMap512-LargeGRU-results.md)
- [候选排序](../../docs/candidate_ranker_comparison.md) · [候选扩展](../../docs/adaptive_candidate_supplement.md) · [冻结地图消融](../../docs/frozen_candidate_ablation.md)
- [合成 CPU 基准](../synthetic_cpu_benchmark.json) · [合成训练检查](../synthetic_overfit.json)

## 静态地图

[早期 H3](../static_map_h3_primary.md) · [256 与 512 维](baselines/StaticMap512-comparison.md) · [V2 结果](static/v2/) · [V2 与 V3](static/v3/区域指标对照.csv)

| 静态版本 | 选中轮次 | 未见验证区域内物体宏 F1 | 邻近 F1 | 物体方位 F1 | 跳数准确率 |
|---|---:|---:|---:|---:|---:|
| V2 基线 | 21 | 36.43% | 43.52% | 38.71% | 88.88% |
| V3 分槽 | 22 | 98.62% | 84.95% | 70.58% | 87.92% |

## 专项分析

[逐轮模块筛选](diagnostics/pruning/说明.md) · [全量与选轮外配对增益](diagnostics/pruning/模块筛选.csv)

[未见场景、指令与失败分析](diagnostics/historical/00-历史分析.md) · [预训练与微调](diagnostics/finetuning/微调前后全量对照.csv) · [R5 和 R6 预训练配对分析](diagnostics/pretraining/说明.md)

历史报告按当时的评测口径和代码提交解读。R6 的预训练补测与正式闭环结果分列。逐条结果保留指令编号和指标，原始文本、模型权重、地图数据和运行日志不随报告发布。空白指标表示未测或未满足统计条件。
