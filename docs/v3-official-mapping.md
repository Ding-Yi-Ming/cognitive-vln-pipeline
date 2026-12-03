# V3：R2R-CE 官方配置、随机任务局部建图与最终全图补漏

本协议新增 `configs/v3-r2r-official.json`，保留 `configs/v3.json` 与既有 V2/V3 产物和实验入口。旧图不能假冒新协议地图。

## 1. 官方设置与研究设置

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。仿真器内部使用官方 `.navmesh` 执行碰撞/移动并记录场景及网格 SHA256（实验环境身份），但建图 Agent、任务选择、几何生成和全局审查均不能读取/查询它的通行区域、island、最短路径或点的位置。真实机器人不需要该文件。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图任务预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图默认与评测均使用官方前向 RGB-D；正常导航任务期间的真实转向环顾计入官方 500 动作预算；最后独立补图阶段另有明确上限。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。新旧评价设置不能直接混比。

## 2. 固定随机任务：前几次扫干净局部，最后一次补齐全图

- 保持随机种子 173 和原始随机抽样：5 条不同轨迹组的建图任务、20 条独立留出评测任务。建图前冻结 `split.json`，任务 ID、顺序均不得根据地图或指令调整；本协议执行完整预采样序列，第 5 条（或配置的最后一条）固定负责全图补漏。不能读取目标位置、参考路线或官方可通行地图。
- 前 N−1 条任务阶段优先完成指令，并充分观察沿途房间、走廊、侧面、身后与门口。只补当前经过区域中的未知/不确定空间，避免额外重复扫描已见区域。若局部有难以解释的空白、遮挡或模糊边界，主动找真实安全视角确认；如果已识别开放门或通道、能够观察到另一片空间，则记录门、可见内容及边界，把深入其他区域的探索推迟到最后，不把开放边界假装成墙。
- 局部任务结束时记录真实 STOP 位姿 `task_end_step`。无待确认局部缺口可以零额外动作结束；有局部候选缺口应继续补采（`explore_after_stop:true`），或明确说明是已看到的区域延续而暂缓（`deferred_frontiers` 绑定真实候选和图像证据），或报告具体安全/预算阻碍（`local_blocked:true`）。POST_TASK 局部移动须声明局部补漏目的。控制器用实际原任务轨迹和已观测自由空间构建固定锚点的可接近包络，默认沿已知路径距任务轨迹最多 2 m，避免探索路线递归扩大区域；该距离只是保守的可调约束，不是地图面积比例，也不等于精确房间分割。门是否为通往其他区域的已观察边界由 GPT 根据真实图像判断。
- 全程保留官方前向 RGB-D、15° 转向和 0.25 m 前进。正常采集每个真实动作的观测。任务起点及累计约 1.5 m 检查视野缺口，不强制 360°；只在可获得新证据的方向实际转身、逐方向更新地图。已知墙壁阻挡后方未知区域，已充分观察的视角不刻意重扫。常规导航动作仍以深度/碰撞安全检查为准。视角重用距离、射线范围、环顾动作比例均保持前一版本研究设置。
- **最后一次任务完成或终止后，必须进入全图补漏/检查阶段**（若出现 API/运行错误，保存现场并报告未完成）。从真实终点继续，不重新选任务或瞬移；取消局部包络，允许沿已知路径返回以前暂缓的开放通道、确认地图其余缺口和真实连接。先前暂缓的 frontier 坐标、理由和真实图像证据传给最终 GPT（包括首个全图检查请求的联系表）。全图阶段不允许继续把 frontier 推迟到后续任务。只有传感器连通/未知边界检查通过，且 GPT 确认没有其他待确认可达区域，才接受 `end:true` 为全图完成；若无法安全继续，则明确 `blocked:true` 和原因，结果仍为未完成。前期局部检查通过不代表整图完成。
- 预算：官方每条导航任务仍最多 500 动作；前期局部补采共享该任务剩余额度。最后全图补漏拥有独立可配置的 500 真实动作上限（`mapping.post_task_exploration.final_global_max_actions`，不是官方任务动作上限，也不是最少探索动作数）。任务的动作/距离/成功率只统计到 `task_end_step`，地图融合所有实际观测。全图已足够充分时允许额外动作 0，只进行最终检查。所有任务间的重置不构造虚假连接。
- 记录 `route_surveys`、真实帧与转向索引、`post_task.scope`（local_region/global_completion）、终止原因和额外动作数、`deferred_frontiers`（坐标和真实证据引用）。`coverage_progress.json` 分别统计局部和最终全图补采，不设最低决策次数或固定新增格数门槛。
- `v2/coverage.py`：`sensor_connected` 默认。仅使用记录的 RGB-D、自身位姿及实际无碰撞移动，构建首个建图起点的已知连通域。观察到自由但没有确认连接的区域保留为待确认证据，不生成有效导航节点、不伪装成墙；不使用官方 island。实际走过的中心格与相邻运动记录保护狭窄路径不被过度净空筛除；尚未走过的区域仍须通过传感器自由空间与机器人净空检查。高、低层图均需连通，高层边须展开为连续底层路径。
- **任务级完成检查不是绝对覆盖率。** 每条任务结束后检查：首起点有效图连通、没有未连接的真实访问点、没有可从已见自由空间安全接近的 actionable frontier，至少有一条 GPT 主动 STOP 的正常任务、实际走过轨迹之外存在 RGB-D 自由空间证据。frontier 边界阈值 0.2 m、接近距离 0.5 m 是研究启发式；小边界/其他未确认区域继续保留并交给 GPT 复核。每条任务新增自由/障碍/观测状态格数仅为报告指标，不设固定新增格数阈值、最少探索次数、决策检查间隔或连续稳定检查。只有执行固定随机任务序列且最终全图补漏通过，才允许冻结；即使早期局部证据已经收敛，也不提前宣称整图完成。若最终动作/请求预算耗尽或安全受限仍缺证据，则报告不完整，不宣称地图完整。STOP 是 GPT 任务完成判断，并不是官方成功率验证。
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

可用 `--teacher interactive` 逐次写入 `action-XXX.json`；对应 `request.json`、图像（包括有新证据的方向 `survey-XXX.jpg`）与 `mapping_prompt.json` 已包含提示词和上下文。如果无 YOLOE 模型，构建可加 `--no-detector` 仅使用 GPT 和深度记录。任务级检查未通过时查看 `coverage_progress.json` / `exploration_audit.json`。如果之前因 GPT 请求预算等中断且尚有预采样任务未执行，resume 只执行固定随机顺序中的下一条任务，不重排且不恢复已结束的任务（不占用评测任务）：

```bash
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture" --resume
# GPT 总请求上限不够时，用户可显式设定 --teacher-max-calls N。
```

最终 GPT 复核若仍提出补采请求，不写最终地图；当前版本的 resume 只支持剩余预采样任务，不支持追加已经结束的全图阶段。可在新的建图实验中提高最终全图补漏的上限（仍按相同随机采样协议，绝不根据官方地图选择任务或填补遗漏）。旧冻结地图不覆盖。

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
