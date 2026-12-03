# V3：R2R-CE 官方配置、随机任务驱动的自适应建图与证据审查

本协议新增 `configs/v3-r2r-official.json`，保留 `configs/v3.json` 与既有 V2/V3 产物和实验入口。旧图不能假冒新协议地图。

## 1. 官方设置与研究设置

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。仿真器内部使用官方 `.navmesh` 执行碰撞/移动并记录场景及网格 SHA256（实验环境身份），但建图 Agent、任务选择、几何生成和全局审查均不能读取/查询它的通行区域、island、最短路径或点的位置。真实机器人不需要该文件。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图任务预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图默认与评测均使用官方前向 RGB-D；建图期间会进行真实转向环顾（动作同样计入官方 500 动作预算）。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。新旧评价设置不能直接混比。

## 2. 随机任务、优先观测未知区域、自主补充探索

- 保持原始随机种子 173，随机抽取 5 条不同官方轨迹组的建图任务、20 条独立留出评测任务，原任务 ID 与随机顺序不变。建图前冻结 `split.json`；不得依据地图覆盖、起点位置、指令内容或审查请求挑选、替换、重排任务，不能读取目标位置/参考路线。每次执行记录 `mapping_task_selection.json` 中的固定随机顺序。若少于五条时证据检查通过，可以停止建图；后续任务只能是原随机序列的下一条。
- `v2/teacher_mapping.py`：正常任务阶段优先完成指令，同时主动观察沿途的侧面、身后、门口、房间、岔路。已较充分观察的区域直接通行，不额外专门重扫；当任务需要定位、核验地标、避障时仍可使用实时视觉。优先获取未知/不确定区域的新证据，不凭空补齐地图。
- `v2/manual.py`：保持官方前向 RGB-D 和官方动作。在实际每次 15° 转动、每次 0.25 m 前进后记录真实 RGB-D 与位姿。起点和每累计约 1.5 m 检查周围方向的观测缺口（检查不等于强制环顾）；也可提前由 GPT 请求。根据历史图像观察位姿和传感器栅格，从各方向估计能看到的未知边界，已知墙壁阻挡后方未知区域，不重复同一已观测角度/附近有证据连接的视角。默认探测范围 3 m、5 条射线至少 2 条碰到未知才候选，每站最多 3 个目标方向，附近视角重用距离 0.35 m，均为研究启发式而非覆盖率标准。只转向有新证据潜力的方向，真实转回原朝向，逐方向更新地图并重估收益；不会固定每次转满 360°。正常任务阶段环顾动作最多占 65% 的总动作预算、至少保留 64 个动作给导航。
- **任务完成与建图结束分离。** GPT 输出 `stop:true` 时固定 `task_end_step` 和原任务的 STOP 位姿。可同时给出 `explore_after_stop:true`，进入可选 POST_TASK，从实际终点出发自主补采能安全接近的未知入口、房间与未连接区域；不需要可额外探索 0 步，随时 `end:true`，无固定最少探索次数/时长。进入 POST_TASK 后不会自动强制环顾。原任务成绩只计算至 `task_end_step`（不计入可选探索动作），地图则融合全部真实观测。两阶段共用 500 实际动作上限。不同任务的重置不构造虚假连接。
- 每条轨迹记录 `route_surveys`（实际转动索引、位置、目标角度、真实帧）、`survey_turn_actions`、`post_task`（请求、结束原因、动作数）。GPT 的 `survey_cues` 必须绑定实际帧，不能把侧面地标绑定到前方图像。系统向 GPT 提供已见地图、当前连通区域的 frontier，以及已知空间内估计接近距离和可实际执行的方向；估计距离不等于物理通行证明。
- `v2/coverage.py`：`sensor_connected` 默认。仅使用记录的 RGB-D、自身位姿及实际无碰撞移动，构建首个建图起点的已知连通域。观察到自由但没有确认连接的区域保留为待确认证据，不生成有效导航节点、不伪装成墙；不使用官方 island。实际走过的中心格与相邻运动记录保护狭窄路径不被过度净空筛除；尚未走过的区域仍须通过传感器自由空间与机器人净空检查。高、低层图均需连通，高层边须展开为连续底层路径。
- **任务级完成检查不是绝对覆盖率。** 每条任务结束后检查：首起点有效图连通、没有未连接的真实访问点、没有可从已见自由空间安全接近的 actionable frontier，至少有一条 GPT 主动 STOP 的正常任务、实际走过轨迹之外存在 RGB-D 自由空间证据。frontier 边界阈值 0.2 m、接近距离 0.5 m 是研究启发式；小边界/其他未确认区域继续保留并交给 GPT 复核。每条任务新增自由/障碍/观测状态格数仅为报告指标，不设固定新增格数阈值、最少探索次数、决策检查间隔或连续稳定检查。1 条任务达标即可停止；5 条后仍缺证据则报告不完整，不宣称地图完整。STOP 是 GPT 任务完成判断，并不是官方成功率验证。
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

可用 `--teacher interactive` 逐次写入 `action-XXX.json`；对应 `request.json`、图像（包括有新证据的方向 `survey-XXX.jpg`）与 `mapping_prompt.json` 已包含提示词和上下文。如果无 YOLOE 模型，构建可加 `--no-detector` 仅使用 GPT 和深度记录。任务级检查未通过时查看 `coverage_progress.json` / `exploration_audit.json`。如果之前因 GPT 请求预算等中断且尚有建图任务额度，resume 只执行固定随机顺序中的下一条任务，不重排且不恢复已结束的任务（不占用评测任务）：

```bash
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture" --resume
# GPT 总请求上限不够时，用户可显式设定 --teacher-max-calls N。
```

如果提前通过几何检查，但最终复核提出补采请求、且仍有五条建图额度中的余量，则执行原固定随机顺序中的下一条任务，将复查位置作为沿途观测/可选探索提示而非任务选择依据（若预算耗尽仍有缺口，报告未完成）：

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
