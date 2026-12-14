# 冻结语义地图上的轻量导航

这是独立的实验入口。原有 `evaluate` 和 `evaluate-sol` 的默认设置保持不变。

## 复现

在项目根目录设置 `CFG` 和 `MAP`，分别指向评测配置和同一场景的冻结语义地图。每组使用独立输出目录。每条指令独立运行，入口会评测该场景在所选数据划分中的全部指令，包含与建图路线重叠的指令。对外报告时应另列剔除相同轨迹 ID 后的结果。

```bash
OUT="artifacts/landmark-routes-$(date +%Y%m%d-%H%M%S)"
run_landmark_navigation() {
    .sim/bin/python -u -m cognitive_vln.semantic.evaluate_landmark_routes \
        --config "$CFG" --map "$MAP" "$@"
}
run_landmark_navigation --lexical-only --output "$OUT/lexical"
run_landmark_navigation --output "$OUT/minilm"
run_landmark_navigation --ranker models/Qwen3.5-9B --output "$OUT/minilm-9b"
```

MiniLM 使用配置中的 `embedding.weights`，默认检查点为 `models/all-MiniLM-L6-v2`。编码器和可选的 Qwen 使用 `student.model_python` 环境。模型参数量及设备写入 `models.json`，地图预编码开销与任务推理开销分开记录。相同配置可在原目录续跑。切换算法实现时应新建目录。

## 路线如何产生

[LM-Nav 论文第 4.4 节](https://arxiv.org/abs/2207.04429) 和 [官方图搜索实现](https://github.com/blazejosinski/lm_nav/blob/8c6b9e01708aa844518b1c68dae257c90a2d0f02/lm_nav/optimal_route.py) 使用有序地标、逐层累加匹配分、多源 Dijkstra 传播及回溯。本项目移植这部分搜索，保留 [MIT 许可](../cognitive_vln/pipeline/upstream_licenses/LM-Nav.txt)。

本项目在室内 RGB-D 地图上做了以下适配。

1. 用已有地图类别、别名、房间组、门口短语和剩余名词短语提取有序地标。未匹配任何地标时返回失败。该步骤不调用 GPT。
2. 复用地图中的房间特征、物体接近点和门口附近节点。普通观察点不能当成物体接近点，门口附近节点不能证明穿越。纯词法组只使用词表和词面匹配。MiniLM 组额外用 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 的文本余弦相似度。这里没有使用上游的 GPT-3 解析、CLIP 图像打分和导航网络。
3. 在有向可通行图上按距离衰减地标分，按出现次序做图搜索，回溯每个可能终点的路径。终点保留最后一次传播前的分数，避免离开后仍继承终点奖励。对终点和显式起始朝向加软偏好。按地图距离分散最多 10 条候选。
4. 默认执行最高分路线。可选的 Qwen 对相同候选按正序和倒序各做一次单字母打分，用平均 logit 加两倍图搜索评分排序。模型能看到指令、区域序列、转向和终点描述。模型看不到目标、参考路径或任务 ID，导航不向模型输入实时 RGB。
5. 沿用 Habitat 原生动作、实时深度避障及局部恢复。只在控制器返回到达后 STOP。运动出错时重新规划到已选终点。到达选中节点不保证完成指令，官方可通行距离和参考路径只在执行结束后评分。

## 有序地标评分消融

默认的 `orig` 保留第一版（`289b07b`）的经验权重。这些数值没有经过独立校准。下列实验固定指令、地图和编码器，不更新参数。非默认组只用于基础有序搜索，关闭额外的候选重排和上下文增强。

沿用上文的 `CFG`、`MAP` 和 `OUT`。快速检查只在 Habitat 中初始化起点，比较规划终点。完整导航用相同评分组实际执行动作。

```bash
.sim/bin/python -m scripts.audit_landmark_weights \
    --config "$CFG" --map "$MAP" --output "$OUT/endpoint-audit"

run_landmark_navigation --landmark-ablation binary --output "$OUT/binary"
run_landmark_navigation --landmark-ablation local --output "$OUT/local"
```

快速检查默认运行 `orig` 与七组单项消融。可用 `--variants unit keepwalk walkonly global local` 选择其他对照，始终包含 `orig`。两个入口都支持 `--episode-ids`。每组使用独立输出目录，非默认权重写入 `run.json`，切换评分组时不能复用旧轨迹。

| 组名 | 相对原版的改动 |
|---|---|
| `binary` | 通过准入的地标候选统一计 1 分，保留 0.43 回退阈值、绑定质量和空间衰减 |
| `terminal`、`head`、`relation` | 分别取消终点放大、起始方向偏好、末尾相邻地标奖励 |
| `equal_text`、`round_text` | 词面与语义系数分别改为 (1, 1) 或 (0.4, 0.8) |
| `round_walk` | 每米代价从 0.072 改为 0.07 |
| `unit`、`keepwalk`、`walkonly` | 全部评分系数设为 1、仅保留原行走代价、仅将行走代价改为 1 |
| `global`、`local` | 在 `unit` 基础上将距离换算成地图尺度单位 |

全图尺度为冻结有向图中可达节点对的正最短路长度中位数。局部尺度为相邻节点对的正边长中位数，平行边取最短边。两组都用全图尺度换算行走距离。`global` 对地标距离和门口距离也使用全图尺度，`local` 对这两项使用局部尺度。

`plans.json` 保存首选终点、边和地标对齐节点。所有方案完成规划后才用官方目标判分。`comparison.json` 统计终点可通行距离小于 3 米的指令数、相对原版的变化及剔除建图同路线指令后的结果。无可用终点的指令计为未命中。实际成功率和 SPL 以完整导航的 `summary.json` 为准。

## 场景一回归

同一冻结地图、原始起点及朝向，3 米成功标准。81 条指令对应 27 条路线。下表的 66 条排除了建图用的 5 条路线，仍与建图处于同一场景。该场景已用于开发和误差分析，不能代表新场景泛化。

| 导航策略 | 全部成功 | 剔除建图路线后成功 | SPL | 平均终点误差 |
|---|---:|---:|---:|---:|
| 9B 全图文本逐步选择 | 3/81 | 2/66 | 3.30% | 4.61 m |
| 9B 加 BLINK 和 RGB | 54/81 | 44/66 | 57.64% | 2.32 m |
| 词法与图搜索 | 66/81 | 53/66 | 70.14% | 1.72 m |
| MiniLM 与图搜索 | 67/81 | 54/66 | 71.48% | 1.63 m |
| MiniLM 与图搜索，加 9B 重排 | 56/81 | 45/66 | 55.90% | 2.29 m |

MiniLM 在 CPU 上运行，参数量为 22,713,216。模型规模仅指导航时新增的文本编码器。建图依赖已有的 SAM 与 GPT 语义审核，仿真器与运动控制成本也须单列。新策略同时改变了候选、选路和停车方式，和旧策略的差异不能单独归因于模型大小。与相同搜索下的词法组相比，MiniLM 改对 2 条、改错 1 条。启用 9B 重排后，原先正确的 16 条转为失败，原先错误的 5 条转为成功。

目前的路径评分对重复实例、同房间限定、转弯次序及门的两侧仍有局限。若最终节点选错，控制器不会因途中进入官方目标半径而擅自停车。

在原始起点处，把每个候选终点与官方目标之间的可通行距离作为事后诊断，前 1、2、3、5、10 条候选分别覆盖 67、71、72、77、81 条指令。覆盖只说明候选里存在目标附近的点。选择正确终点、实际走到及停车仍是独立要求。

## 跨高度场景的单独对照

原始设置在第二个场景 X7HyMhZNoso 的 141 条指令上，纯词法成功 59 条，MiniLM 成功 62 条。排除 5 条建图轨迹后分别为 53/126 和 55/126。按首轮候选终点与官方目标的可通行距离作事后检查，MiniLM 的首选覆盖 69 条，前十覆盖 124 条。其 79 条失败中，55 条可在其他候选找到合格终点，16 条已有候选均未覆盖，1 条无候选，7 条首选覆盖但未完成停车。官方目标和参考轨迹只用于事后评价。该场景参与了下述改动的开发，后续重跑属于回归测试。

在上面的实验命令中增加以下参数并使用全新的输出目录即可做对照。两个选项均默认关闭，不改变原来的 Qwen 评测。

* `--height-aware` 保留相同候选及图搜索分数，加入本项目的英文指令高度偏好。明确上下楼时，按路径的实际高度序列匹配指令的方向顺序。一个楼梯段的奖励在已有的 0.75 米高度变化阈值处饱和。只提到楼梯位置或指令未要求变高度时，超出单步高度的起伏引入有上限的软惩罚。该选项与 Qwen 重排互斥。此规则无法完全理解隐含的高度变化或复杂指代。
* `--check-progress` 移植 [Nav2 SimpleProgressChecker](https://github.com/ros-navigation/navigation2/blob/5cc04dc901fb0316364ade345cdf77173500c641/nav2_controller/plugins/simple_progress_checker.cpp) 的位置基准、移动半径与重置逻辑，使用其默认的 0.5 米半径和 [Apache 2.0 许可](../cognitive_vln/pipeline/upstream_licenses/Navigation2.txt)。本项目在每次移动命令失败后采样三维位置，用连续失败次数代替 ROS 时间，以免模型延迟影响判断。超过半径时重置基准，连续三次失败仍在基准附近时结束并记为失败。到达仍由原控制器确认。该检查减少无进展的尝试，可能提前结束本可恢复的任务。

```bash
run_landmark_navigation --height-aware --output "$OUT/height"
run_landmark_navigation --height-aware --check-progress --output "$OUT/height-progress"
```

## 跨场景小样本实验

以下开关都默认关闭。在两个评测入口用 `--episode-ids` 指定逐条 ID。缺失或重复的 ID 会报错。比较时先固定未参加建图的轨迹，保留每条轨迹的全部指令，分别核对相同起点下的改善和退化。同轨迹的指令存在相关性，不能按独立样本估算总体收益。

* 地图实验需要可选依赖 `room-refinement`。本项目移植了 [HOV-SG 的距离变换、Otsu 和标记分水岭](https://github.com/hovsg/HOV-SG/blob/main/hovsg/utils/graph_utils.py)，保留 [MIT 许可](../cognitive_vln/pipeline/upstream_licenses/HOV-SG.txt)。输入改用冻结地图的实测通行栅格。项目新增的区域生长沿已验证的连接传播，分水岭只影响代价。固定语义锚点，要求区域连通、目标门口绑定数增加、原有门口绑定保留。跨高度绑定要求唯一一组双向实测通路。仅对归属待定的核心物体调用已有审核，检查 `partition.json` 中的 `pending_core`。不重新识别物体。
* 轻量导航使用 `--instruction-aware` 对高度排序前五名按转向顺序、序数门、终点线索和往返情况加软分。`--adaptive-execution` 启用原进度检查和任务内故障边隔离，优先重试原目标，再尝试同一区域、同一终点线索、图距离不超过 1.25 米的接近点。英文规则可能误解否定、指代和复杂回程。
* RGB 导航使用 `evaluate --navigation-policy map_only --progress-aware`。候选的预计转向与经过门口、已执行动作和已确认穿越分开呈现。指令明确要求移动且有移动选项时，累计位移不足 0.1 米会暂时屏蔽停止。保存原始分数和改选记录。此限制可能影响本可原地结束的任务。

```bash
.sim/bin/python -m cognitive_vln.semantic.refine_navigation_map \
  --map "$MAP" --review-config "$CFG" --output "$OUT/refined"
.sim/bin/python -m cognitive_vln.semantic.evaluate_landmark_routes \
  --map "$OUT/refined/map.json" --config "$CFG" --episode-ids "${IDS[@]}" \
  --instruction-aware --adaptive-execution --output "$OUT/joint"
```

轻量实验可用同一批 ID 比较原图与新图、原策略与新策略四种组合。原策略保留 `--height-aware --check-progress`。除 3 米成功率外，另记 SPL、终点误差、途中到达率和 0.75 米成功率，区分选择、执行及停车问题。仅用任务起点、英文指令、实测地图及运行时观测决策，官方目标和参考轨迹只用于事后计分。

## 冻结图上的指令角色与空间关系对照

以下三个选项逐级包含前一项，均默认关闭。可以在相同的 MiniLM 权重、地图、任务列表及运动控制设置下分别评测。每次选路最多保留 10 条可达候选。导航阶段不使用官方目标、参考路径和任务编号进行匹配。不能与旧的 `--instruction-aware` 或 Qwen 重排同时启用。

| 选项 | 新增的处理 |
|---|---|
| `--contextual-landmarks` | 以物体的真实接近点、所属房间、共享接近点的同室物体、门口对应的房间补充索引。原文和带上下文的文本分别编码。上下文只能辅助已匹配的地标消歧。 |
| `--route-roles` | 对英文指令区分起点、途经、目的地、停车、位置限定和面向参照。停车位置与限定物在同一终点计分。保留不同楼梯段的候选，优先使用地图中已有的房间名称。 |
| `--spatial-routes` | 包含高度排序。对每条完整候选检查有序转向、房间进出、经过与横穿、门口方位和序号、楼梯端点、物体另一侧。各项只改变排序分数，不新增可通行边。 |

```bash
# IDS 为要配对评测的指令 ID 数组，沿用上文函数与路径变量。
for mode in contextual-landmarks route-roles spatial-routes; do
    run_landmark_navigation --height-aware --check-progress "--$mode" \
        --episode-ids "${IDS[@]}" --output "$OUT/$mode"
done
run_landmark_navigation --spatial-routes --adaptive-execution \
    --episode-ids "${IDS[@]}" --output "$OUT/spatial-recovery"
```

图搜索继续使用已移植的 LM-Nav 有序地标算法。参考 [HOV-SG 的房间与物体分层查询](https://github.com/hovsg/HOV-SG/blob/main/hovsg/graph/graph.py) 和 [HSGM 的有序子任务分解](https://github.com/Teacher-Tom/HSGM_public/blob/main/src/agent/agent.py)。本地实现用现有语义绑定、英文短语规则、MiniLM 和有向图做软匹配，未引入上游的分割建图、CLIP 或大模型规划器。各项分数为开发阶段的启发式权重。

`landmark-context.json` 保存接近方向、物体所属房间、相邻物体以及门两侧的索引。只有几何边与规划路线吻合、同时路径经过门槛附近时才给穿门分。语义门口可以支持定位。两者均为规划证据，实际执行仍以控制器轨迹为准。首轮 `decisions[0].scoring` 保存高度分、逐条证据和重排结果，`cues` 的索引对应规范化后的指令。门口缺失、未绑定的物体、复杂指代和重复房型仍会导致误判。未观测到终点以外的门时，不凭候选数猜测“最后一扇门”。

### 保守切换候选路线

`--guarded-routes` 包含 `--spatial-routes`，同时用原始有序搜索独立生成另一组候选。两组共用冻结图、文本编码器和已有地图向量，分别生成最多 10 条路线。新增的指令编码计入开销。两组的原始分数受分词和线索数影响，不能直接相加。

两组首选用同一份停车描述比较。终点相同、空间方案没有目标的直接接近点、跨层要求匹配更差、丢失所属房间或同时满足的位置限定时，保留原始方案。其他情况需要直接绑定、所属房间、共同地标、楼层变化、描述用词或区域横穿距离至少一项有明确改善，才会切换。接近门边只证明位置，穿门证据依旧单独核对。该策略会放弃仅有转弯或门序支持的调整。地图本身存在漏标时，两组也可能同时出错。

```bash
run_landmark_navigation --height-aware --adaptive-execution \
    --episode-ids "${IDS[@]}" --output "$OUT/ordered-recovery"
run_landmark_navigation --guarded-routes --adaptive-execution \
    --episode-ids "${IDS[@]}" --output "$OUT/guarded-recovery"
```

`decisions[0].scoring.guard` 记录两组候选终点、首选证据、切换原因及结构化线索。最终候选覆盖率只按入选组计算。使用同一批诊断样本迭代后的比较属于开发集回归。

为复现原始检索，即使最后一批不足 128 条，也要将原文和上下文分批独立编码。编码器会按批次最长文本补齐。改变补齐长度可能使接近并列的分数发生微小变化，进而改变地标对齐位置和路径平滑结果。比较两组路线时，应同时核对终点、地标对齐、图边、平滑路径、动作轨迹和最终停车结果。
