# Cognitive-VLN 持久地图实验协议

## 本地环境和数据边界

- 仿真进程为 Python 3.9.23、Habitat-Sim 0.3.3 headless EGL、NumPy 1.26.4、Pillow 11.3.0、Pydantic 2.12.5。模型进程为 Python 3.12.3、PyTorch 2.8.0+cu128、Transformers 5.3.0、Ultralytics 8.4.28。复用 `.sim`、`.model` 和 NVIDIA A100 80 GB。 `inspect-env` 输出运行环境和本地资源路径。
- 场景为 Matterport3D 官方示例住宅 `17DRP5sb8fy`。使用已下载的 R2R-CE v1-3 官方 `train` 指令和参考轨迹。以固定 seed 173 打乱场景内 25 组官方 trajectory ID，预留 10 组建图和另 4 组测试，每组选一个官方表述。四个测试回合对建图未见，场景和数据集分区均已见。分组选择只用路线 ID 和指令。测试输入为起点、初始朝向和原指令。评测读取终点和参考路线。
- GT 位姿是定位假设。Habitat NavMesh 供初始位姿校验、仿真动作和回合后的指标计算使用。策略、建图与局部控制器只接收 RGB-D、位姿、碰撞反馈及持久地图。前向 RGB 为 224×224，深度为 256×256，HFOV 90°，相机高 1.25 m。前进 0.25 m，转向 15°。扫描执行实际旋转，报告扫描动作数和观测数。控制器在移动前检查当前深度与栅格，碰撞进入回合内短期障碍覆盖层。原始数据及历史实验位于独立目录。

## 复现

```bash
SIM=.sim/bin/python
PIPE=artifacts/persistent-pilot
$SIM -m cognitive_vln.cli pipeline inspect-env
$SIM -m cognitive_vln.cli pipeline split --output "$PIPE/split-preview.json"
$SIM -m cognitive_vln.cli pipeline build-map --teacher mock --tasks 10 --output "$PIPE/maps"
$SIM -m cognitive_vln.cli pipeline validate-map "$PIPE/maps/snapshot-10/map.json"
$SIM -m cognitive_vln.cli pipeline visualize-map "$PIPE/maps/snapshot-10/map.json" --output "$PIPE/map.png"
$SIM -m cognitive_vln.cli pipeline ablation --maps "$PIPE/maps" --budgets 0,1,3,5,10 --budget-sweep --output "$PIPE/qwen"
$SIM -m cognitive_vln.cli pipeline ablation --maps "$PIPE/maps" --budgets 0,1,3,5,10 --budget-sweep --scorer rules --output "$PIPE/rules"
```

`--config` 和 `--seed` 放在子命令前。用 `--budgets 1` 和 `--levels F` 独立从已冻结地图上运行学生。评测可续跑。每个已提交 episode 由独立 JSON 文件恢复，依据源代码指纹、地图指纹、模型、分组及配置核对运行身份。建图逐回合保存可续写快照。新策略或者新数据配置使用新的输出目录。

## 地图版本 1

Habitat 世界为右手坐标系。世界 (Y) 向上，机器人零 yaw 时朝 (-Z)，yaw 绕 (+Y) 左转为正。栅格原点为世界坐标原点，水平分辨率与高度分箱配置化。单位为米。

| 层 | 存储及生成逻辑 |
|---|---|
| L1 | `occupancy.json` 保存带符号的深度投票、机器人实际走过的栅格、分辨率/原点/半径。相机内外参用于深度反投影。无有效投票且未走过的格子为 unknown。部分缺测像素不投票。快照中观察引用指向上一级运行目录的 JPEG 和压缩深度文件。 |
| L2 | `map.json` 保存存在实走证据的节点和有向边。临近且传感器确认可连接的已访问点合并。节点间隔按实走距离生成，分岔和几何窄口带独立类型。每条有向边含折线、长度、起点和终点切向、状态、证据引用与遍历次数。反向需要独立执行验证。 |
| L3 | YOLOE 基于当前 RGB 的实例分割与深度投影。按类别、位置和观察锚点合并稳定实例，深度不足时坐标为空。Teacher 可以关联观测过的实体、记录区域类别和追加属性。多条、冲突或低置信声明保留来源和证据。 |
| L4 | 边事件沿弧长排序，保存实例、类别、相对侧、朝向、证据与可信度。左右由路径切向计算，反向从实际反向边重新导出。深度窄口和门表面检测只支持待验证空间事件。房间归属推断单独标记，只有验证过的事件可完成硬阶段。 |
| L5 | 有限宽度图搜索按需拼接邻接边与 1–3 跳路径。固定结构包含朝向、途经事件、终点区域和地标、重复次数、可信度、覆盖及未知长度。边中间可投影定位并从剩余有向路段重新规划。 |

真实可用快照附带占据栅格 SHA-256，冻结地图引用内容与 Teacher/学生轨迹单独保存。地图保存观测位姿与环境事实。学生访问历史、失败栅格覆盖层、进度和停止状态按回合重置。前沿候选来自当前观测和栅格，执行后才可在建图期升级为走过的边。

## Teacher 和学生接口

建图按在线交互进行。Teacher 获得当前指令、RGB 图像、深度分位数、位姿、当前阶段、局部实体和合法候选。返回 JSON 含 `selected_candidate_id`、`instruction_stage`、`semantic_observations`、`proposed_relations`、`proposed_events`、`candidate_scores`、`decision_evidence`、`uncertainty`。标注必须引用本次画面或已观察实体，坐标与通行状态由程序决定。未验证的语义关系保留为 inferred 或 unknown。请求哈希覆盖输入和图片，已验证响应写入缓存。每次重试消耗一次持久调用额度，失败落盘且回退到规则。

| Teacher 模式 | 用途 |
|---|---|
| `mock` | 规则选择候选与真实动作闭环。只生成传感器/规则语义，调用次数为零。 |
| `replay` | `--replay-cache` 指向真实或测试缓存。用同样的模型名、预算外的请求参数及种子恢复已有响应。缓存缺失显式记录并回退规则。 |
| `gpt` | 将配置的 `teacher.model` 和 `teacher.max_calls_total` 分别设为模型 ID 与明确的正数上限。环境变量 `MAP_LLM_API_KEY` 或 `OPENAI_API_KEY` 提供凭据，可用 `MAP_LLM_BASE_URL` 或 `OPENAI_BASE_URL` 指定兼容接口。开始真实请求需要显式选择 `--teacher gpt`，默认预算为零。 |

`CandidateScorer` 接受指令、任务状态与候选，返回合法 ID 的分数和遥测。现有 Qwen3.5-0.8B 标签为 0.8B 量级，完整模型额外含视觉模块。冻结权重，BF16，单个文本 forward 取候选单 token 的 logits，生成 token 数为零。地图片段、深度可行性、指令阶段、动作、重规划与任务预算均由程序提供。明确的距离/转向状态和少于两个有实际意义选项的决策可以绕过模型。规则模式独立提供基线。同一接口可接后续轻量排序、进度和 STOP 头。

## 实验指标

| 层级 | 输入 |
|---|---|
| A | 从当前传感器实时构建的局部候选与短期状态。 |
| B | A 加预建占据及普通有向拓扑。 |
| C | B 加地标和区域语义。 |
| D | C 加有序有向事件。单跳搜索预算同 C。 |
| E | D 加最多三跳的前瞻。候选集合允许变化。 |
| F | E 加规则解析、顺序与停止状态。 |

A–F 使用同一场景、同一测试任务、同一学生模型权重、同一控制器和传感器。每个评分器对 1 回合快照跑全消融，对 0/3/5/10 回合快照跑 F。正式 GPT 地图下可增加 `--semantic-source detector` 的等地图、等帧数对照，该选项去除 Teacher 实体、属性和关系。也可保留一份全模态运行结果用于比较 Teacher 自身走过的区域差异。

SR 要求发出 STOP 且终点到目标的 geodesic 小于 3 m。SPL 使用同起点到目标 geodesic 和实走长度。OSR 取轨迹上的最佳 geodesic。nDTW/sDTW 使用官方公式及精确 DTW。候选召回是在参考路线附近的决策中，合法候选是否包含向下一参考点推进的路径的代理指标。覆盖率用参考点所在格子是否已知 free 计算，已探索面积为观察到的 free cell 与实走栅格集合的面积。两项召回/覆盖都属于事后诊断。逐回合失败类别为启发式归因。

`maps/mapping_metrics.json` 记录建图预算、观察、轨迹长度与覆盖。 `qwen/metrics.json` 或 `rules/metrics.json` 提供分组均值，CSV 和 JSONL 保留逐回合结果。 `model_runtime.json` 给出参数量、权重与内存，episode JSON 记录候选集、mask、Qwen 输入及 logits、低层动作和实际位姿。测试期 GPT 调用字段为 0。

## 后续训练接口

保留包含候选证据、Teacher 分数、实际执行轨迹、事件对齐与停止反馈的逐回合记录。获得真实 GPT 轨迹并验证地图信息收益后，以互斥场景划分训练、开发、评测，先训练 40M 与 85M 候选排序学生，再比较 250M；同一个 scorer 接口用于训练后部署。预留独立的阶段、排序和 STOP 头。推理报告视觉与语言参数、部署内存和端到端时延。

参考 [R2R-CE 指标实现](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/measures.py) 和 [R2R-CE 任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml)。
