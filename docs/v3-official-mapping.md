# V3：R2R-CE 官方配置、任务驱动的顺带建图与证据审查

本协议新增 `configs/v3-r2r-official.json`，保留 `configs/v3.json` 与既有 V2/V3 产物和实验入口。旧图不能假冒新协议地图。

## 1. 官方设置与研究设置

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。仿真器内部使用官方 `.navmesh` 执行碰撞/移动并记录场景及网格 SHA256（实验环境身份），但建图 Agent、任务选择、几何生成和全局审查均不能读取/查询它的通行区域、island、最短路径或点的位置。真实机器人不需要该文件。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图任务预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图默认与评测均使用官方前向 RGB-D；建图期间会进行真实转向环顾（动作同样计入官方 500 动作预算）。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。新旧评价设置不能直接混比。

## 2. 少量正常导航任务顺带建图

- 保持 20 条留出评测任务原样不变，最多执行 5 条建图任务。事先从其余不同官方轨迹组中预留最多 15 个候选（场景不足则更少），不读目标位置或参考路径。第一次沿用原始第一条建图任务。以后根据已走轨迹、任务起点和指令词语的互补性、传感器已发现的 frontier 接近点及 GPT 审查请求，选择未执行的真实任务。欧氏距离只用于排序，不足以证明通行，也不能预测任务实际路线。每次选择依据写入 `mapping_task_selection.json`。
- `v2/teacher_mapping.py`：GPT 的第一目标始终是完成原始导航指令；当多个安全动作对任务进展相近，优先选择能获得新视角的动作。不能只看任务目标方向：主动观察沿途两侧与身后的房间、门、岔路及地标；允许要求关键位置的环顾，但不为画图进入无关房间。判定任务完成时立即 STOP，绝不进入独立 EXPLORE 阶段。
- `v2/manual.py`：在官方前向相机设置下，正常的每次 15° 转动、每次 0.25 m 前进均保存真实 RGB-D 与位姿，包含碰撞后的实际观测。任务起点、实际累计行进约 1.5 m 后，以及 GPT 请求的重要新位置，执行一次原地 360° 环顾：24 次官方 15° 左转，返回原朝向。连续环顾至少相隔 0.75 m 行进距离；每次真实转动都保存 RGB-D，GPT 收到同一位置的前/左/后/右四张带真实帧编号的图。长距离前进宏动作在环顾检查点暂停，避免略过沿途环境。默认环顾最多使用官方动作预算的 65%，保留至少 64 个剩余导航动作；若不足则继续正常导航，不强制环顾。上述距离和预算是研究策略，不是官方固定设置。每条真实任务结束后融合所有新证据、检查地图；`task_end_step` 必须等于最后实际动作索引。后续任务从其官方给定起点初始化，不把任务间重置伪造为一条连接边。500 动作上限不变，环顾全部计入该上限。
- 每条轨迹记录 `route_surveys`（真实转动索引、位置、四方向帧）、`survey_turn_actions` 与 `distance_since_last_survey_m`。GPT 的 `survey_cues` 必须绑定对应真实帧，不能把身后的地标错误归到前方图像。
- `v2/coverage.py`：`sensor_connected` 默认。仅使用记录的 RGB-D、自身位姿及实际无碰撞移动，构建首个建图起点的已知连通域。观察到自由但没有确认连接的区域保留为待确认证据，不生成有效导航节点、不伪装成墙；不使用官方 island。实际走过的中心格与相邻运动记录保护狭窄路径不被过度净空筛除；尚未走过的区域仍须通过传感器自由空间与机器人净空检查。高、低层图均需连通，高层边须展开为连续底层路径。
- **任务级完成检查不是绝对覆盖率。** 每条任务结束后检查：首起点有效图连通、没有未连接的真实访问点、没有可从已见自由空间安全接近的 actionable frontier，至少有一条 GPT 主动 STOP 的正常任务。frontier 边界阈值 0.2 m、接近距离 0.5 m 是研究启发式；小边界/其他未确认区域继续保留并交给 GPT 复核。每条任务新增自由/障碍/观测状态格数仅为报告指标，不设固定新增格数阈值、最少探索次数、决策检查间隔或连续稳定检查。1 条任务达标即可停止；5 条后仍缺证据则报告不完整，不宣称地图完整。STOP 是 GPT 任务完成判断，并不是官方成功率验证。
- `v3/review.py`：整体自建地图、真实节点及拓扑、全部原始 RGB 观测缩略联系表、动作与传感器证据索引交给 GPT。审查区域/门/地标和可能漏看的入口，返回需补采节点。所有像素选择必须引用真实 frame:view，由深度定位。GPT 无权直接修改栅格、创造边或杜撰证据；有复查请求或语义节点没有区域证据则拒绝冻结 V3。即使审查通过，也不能断言未观察的隐蔽区域不存在。
- `v2/reference_audit.py`：独立的**冻结后**评价入口，才允许使用官方 NavMesh，输出真实覆盖率、误通行率、漏建面积、IoU 等；只读冻结地图并报告 SHA256，不生成、修改任何导航图，也不把 GT 指标、缺失坐标或岛屿位置反馈给任务选择或建图策略。旧参考辅助模式 `observed_verified`、`oracle_reference` 禁止进入建图或 V3 评测流程。
- 新官方配置默认不提供临时方向局部候选，优先已有重要拓扑/地标与底层已验证几何节点；若没有高层候选则纳入附近低层节点。实际开始位姿需要通过有效路径接入图，接不入则报告 `start_unattached`，不保留孤立临时节点。允许局部候选的研究消融也不得离开验证域。

## 3. 新协议运行

准备仓库 README 所述仿真场景、R2R 标注、权重及 `.sim`。通过环境变量 `MAP_LLM_MODEL`、`MAP_LLM_API_KEY`（可选 `MAP_LLM_BASE_URL`）配置视觉 GPT。所有请求有显式预算和 ledger。

```bash
SIM=.sim/bin/python
CFG=configs/v3-r2r-official.json
ROOT=artifacts/v3-r2r-official
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture"
$SIM -m cognitive_vln.v2.build --config "$CFG" --capture "$ROOT/capture" --output "$ROOT/geometry"
$SIM -m cognitive_vln.v3.map --config "$CFG" --map "$ROOT/geometry/map.json" --review-mode gpt --output "$ROOT/map"
$SIM -m cognitive_vln.v3.evaluate --config "$CFG" --map "$ROOT/map/map.json" --modes compact full --output "$ROOT/eval"
```

可用 `--teacher interactive` 逐次写入 `action-XXX.json`；对应 `request.json`、图像（包括四方向 `survey-XXX.jpg`）与 `mapping_prompt.json` 已包含提示词和上下文。如果无 YOLOE 模型，构建可加 `--no-detector` 仅使用 GPT 和深度记录。任务级检查未通过时查看 `coverage_progress.json` / `exploration_audit.json`。如果之前因 GPT 请求预算等中断且尚有建图任务额度，resume 选择下一条未执行的真实任务，绝不恢复已结束任务的探索（不占用评测任务）：

```bash
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture" --resume
# GPT 总请求上限不够时，用户可显式设定 --teacher-max-calls N。
```

如果提前通过几何检查，但最终复核提出补采请求、且仍有五条建图额度中的余量，则优先选起点靠近需确认地点的下一条真实任务（不保证该任务一定经过该处；若预算耗尽仍有缺口，报告未完成）：

```bash
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture" --resume --revisit "$ROOT/map/review_status.json"
# 重新构建/复核时使用新的输出目录，旧冻结图不覆盖。
$SIM -m cognitive_vln.v2.build --config "$CFG" --capture "$ROOT/capture" --output "$ROOT/geometry-r2"
$SIM -m cognitive_vln.v3.map --config "$CFG" --map "$ROOT/geometry-r2/map.json" --review-mode gpt --output "$ROOT/map-r2"
```

## 4. 冻结后独立评价（可选）

```bash
$SIM -m cognitive_vln.v2.reference_audit --map "$ROOT/map/map.json" \
  --navmesh data/mp3d_example/scenes/mp3d/17DRP5sb8fy/17DRP5sb8fy.navmesh \
  --output "$ROOT/post_freeze_reference_audit.json"
```

只在地图已经冻结后执行。实验中不可根据该评价提供的遗漏位置补采同一次被评测地图；若改进通用策略，需在新的数据/场景上重新建图评价。旧导出没有 `mapping_start_xyz` 时须显式提供 `--start X Y Z`。

## 5. 真实场景旧图审计（17DRP5sb8fy，仅历史事后结果）

以旧 V3 地图同一 0.10 m 栅格和层高，用官方 NavMesh Detour 离线采样：官方主区域 5258 格，独立岛 121 格；旧有效可走 4224 格（4031 格主域有效，193 格主域外，其中 79 格属于次岛，114 格不在官方 NavMesh）。遗失的 1227 格中 480 格已有自由空间证据、747 格未观察；旧观测中有 480 格原本被净空筛除但官方允许通行；历史对照可识别这一问题，但当前 sensor_connected 不能依据官方结果恢复它们，只能依据实际通行轨迹和新增传感器证据逐步确认。旧自由观测和官方主域的交集为 4511/5258 = 85.79%，不是自主建图时可用的信息。

之前用官方 NavMesh 得到的几何上限图只属于历史参考诊断，不是自主建图结果；本协议已删除生成参考辅助图的入口。新的 Habitat/RGB-D/GPT 实验仍需依赖实际场景 GLB、仿真运行时和 API 配置完成；多楼层的连通性扩展不在此单楼层协议内。
