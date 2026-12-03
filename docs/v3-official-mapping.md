# V3：R2R-CE 官方配置、主动建图与传感器探索收敛

本协议新增 `configs/v3-r2r-official.json`，保留 `configs/v3.json` 与既有 V2/V3 产物和实验入口。旧图不能假冒新协议地图。

## 1. 官方设置与研究设置

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。仿真器内部使用官方 `.navmesh` 执行碰撞/移动并记录场景及网格 SHA256（实验环境身份），但建图 Agent、几何生成和全局审查均不能读取/查询它的通行区域、island、最短路径或点的位置。真实机器人不需要该文件。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图探索预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图默认与评测均使用官方前向 RGB-D；GPT 可执行真实转向扫描。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。新旧评价设置不能直接混比。

## 2. 主动建图、几何验证与语义复核

- `v2/teacher_mapping.py`：实际 GPT 系统提示词。TASK 阶段优先完成指令，同等安全路径优先新视角；STOP 后单独 EXPLORE，利用真实 RGB-D、已见栅格、已访问次数和沿已知连通区域计算的 frontier 路径距离探索，允许回退/扫描。GPT 只选择合法方向/步数，或结束并报告缺少证据。它不接收目标坐标、官方参考路线、未观察的 NavMesh 栅格或评测任务。
- `v2/manual.py`：采集保留真实动作和 RGB-D、逐次提示/回复及覆盖进度。`task_end_step` 切分任务动作与额外探索动作。每个采集会话最多 500 动作；探索可从最后实际位姿继续，不能瞬移到未见位置。少于五条映射任务达标即可停止；如果没有达标，继续补采而不是自动认定完整。5 条任务是上限而非固定需求。
- `v2/coverage.py`：`sensor_connected` 默认。仅使用记录的 RGB-D、自身位姿及实际无碰撞移动，构建首个建图起点的已知连通域。观察到自由但没有确认连接的区域保留为待确认证据，不生成有效导航节点、不伪装成墙；不使用官方 island。实际走过的中心格与相邻运动记录保护狭窄路径不被过度净空筛除；尚未走过的区域仍须通过传感器自由空间与机器人净空检查。高、低层图均需连通，高层边须展开为连续底层路径。
- **停止是启发式收敛，不是真实覆盖率。** 从已知自由与未知的边界中提取可通过已知自由区域接近的候选 frontier，默认近似边界长度阈值 0.2 m、最大接近距离 0.5 m。每五次决策检查一次，至少 15 次有效探索决策、连续三次检查均无可接近的候选 frontier、每次新增观测证据不超过 10 个 0.1 m 栅格状态、无实际访问但未连接的位置。小边界及其他未确认区域继续记录，交给 GPT 审查；未知永不自动补成可走/障碍。若达到动作或请求预算而不收敛，则记录未完成，继续补采；不能宣称 100% 真实覆盖。所有阈值皆为初始可调研究参数。
- `v3/review.py`：整体自建地图、真实节点及拓扑、全部原始 RGB 观测缩略联系表、动作与传感器证据索引交给 GPT。审查区域/门/地标和可能漏看的入口，返回需补采节点。所有像素选择必须引用真实 frame:view，由深度定位。GPT 无权直接修改栅格、创造边或杜撰证据；有复查请求或语义节点没有区域证据则拒绝冻结 V3。即使审查通过，也不能断言未观察的隐蔽区域不存在。
- `v2/reference_audit.py`：独立的**冻结后**评价入口，才允许使用官方 NavMesh，输出真实覆盖率、误通行率、漏建面积、IoU 等；只读冻结地图并报告 SHA256，不生成、修改任何导航图，也不把 GT 指标、缺失坐标或岛屿位置反馈给探索策略。旧参考辅助模式 `observed_verified`、`oracle_reference` 禁止进入建图或 V3 评测流程。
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

可用 `--teacher interactive` 逐次写入 `action-XXX.json`；对应 `request.json`、画像与 `mapping_prompt.json` 已包含提示词和上下文。如果无 YOLOE 模型，构建可加 `--no-detector` 仅使用 GPT 和深度记录。探索未收敛时检查 `coverage_progress.json` / `exploration_audit.json`，延长同一个映射任务的探索（不占用评测任务）：

```bash
$SIM -m cognitive_vln.v2.manual --config "$CFG" --teacher gpt --output "$ROOT/capture" --resume
# GPT 总请求上限不够时，用户可显式设定 --teacher-max-calls N。
```

如果最终复核提出补采请求：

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
