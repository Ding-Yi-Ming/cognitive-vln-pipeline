# V3：R2R-CE 官方配置、主动建图与完整图验收

本协议新增 `configs/v3-r2r-official.json`，保留 `configs/v3.json` 与既有 V2/V3 产物和实验入口。旧图不能假冒新协议地图。

## 1. 官方设置与研究设置

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。官方 `.navmesh` 文件显式加载，记录场景与网格 SHA256。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图探索预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图默认与评测均使用官方前向 RGB-D；GPT 可执行真实转向扫描。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。新旧评价设置不能直接混比。

## 2. 主动建图、几何验证与语义复核

- `v2/teacher_mapping.py`：实际 GPT 系统提示词。TASK 阶段优先完成指令，同等安全路径优先新视角；STOP 后单独 EXPLORE，利用真实 RGB-D、已见栅格、已访问次数和沿已知连通区域计算的 frontier 路径距离探索，允许回退/扫描。GPT 只选择合法方向/步数，或结束并报告缺少证据。它不接收目标坐标、官方参考路线、未观察的 NavMesh 栅格或评测任务。
- `v2/manual.py`：采集保留真实动作和 RGB-D、逐次提示/回复及覆盖进度。`task_end_step` 切分任务动作与额外探索动作。每个采集会话最多 500 动作；探索可从最后实际位姿继续，不能瞬移到未见位置。少于五条映射任务达标即可停止；如果没有达标，继续补采而不是自动认定完整。5 条任务是上限而非固定需求。
- `v2/coverage.py`：以首个建图任务起点所在官方物理 island 为域。独立 island 不进入有效导航 mask，不伪装成墙。将传感器证据与 NavMesh 已含官方半径的区域相交，不重复应用 EDT 净空筛除；每个邻接用双向无滑动试步校验，点位置投影仅接受厘米级近邻。高、低层图均需全连通，且每条高层边必须是连续底层路径。栅格离散造成断链时必须报告失败，而不是伪造边。
- `observed_verified` 默认：离线参考辅助验证，只允许已有自由观测证据的官方主域栅格；100% 采样覆盖和单一连通分量才会导出几何图。官方先验参与筛选和停止验收，故**不是无 NavMesh 先验的纯传感器方法**。离线覆盖审计可查看漏测栅格绝对坐标，但不输入 GPT 在线探索提示。
- `oracle_reference` 显式消融：使用官方主域几何，并单独标记 `reference_only_cells`，用于上限诊断。不能把未观察位置称为已探索、不得与默认传感器证据图混报。`sensor_legacy` 旧版不使用这个验收。
- `v3/review.py`：整体真实地图、实际节点及拓扑、全部原始 RGB 观测缩略联系表、动作与证据索引交给 GPT。审查区域/门/地标和关系，纠正重复/错误语义，返回需补采节点。所有像素选择必须引用真实 frame:view，由深度定位。GPT 无权直接修改栅格、创造边或杜撰证据；几何不足或语义区域未认定时拒绝冻结 V3，输出 `review_status.json`。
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

可用 `--teacher interactive` 逐次写入 `action-XXX.json`；对应 `request.json`、画像与 `mapping_prompt.json` 已包含提示词和上下文。如果无 YOLOE 模型，构建可加 `--no-detector` 仅使用 GPT 和深度记录。覆盖失败时检查 `coverage_progress.json` / `coverage_audit.json`，延长同一个映射任务的探索（不占用评测任务）：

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

## 4. 真实场景旧图审计（17DRP5sb8fy）

以旧 V3 地图同一 0.10 m 栅格和层高，用官方 NavMesh Detour 离线采样：官方主区域 5258 格，独立岛 121 格；旧有效可走 4224 格（4031 格主域有效，193 格主域外，其中 79 格属于次岛，114 格不在官方 NavMesh）。遗失的 1227 格中 480 格已有自由空间证据、747 格未观察；39.12% 的遗漏可通过去除二次净空筛除恢复。旧有观测的官方主域覆盖 4511/5258 = 85.79%，且仍有两个有效栅格分量（4492 和 19 格），不能冻结默认新地图。

用真实官方 NavMesh 做 `oracle_reference` 几何上限重建和 Detour surface-step 邻接检查：5258 格、146 个底层节点、588 有向底层边、30 个高层决策节点、78 有向高层边，单一连通分量。此为离线几何诊断，不是 Habitat-Sim/GPT 新采集或导航结果。新的 Habitat/RGB-D/GPT 实验仍需依赖实际场景 GLB、仿真运行时和 API 配置完成；多楼层的连通性扩展不在此单楼层协议内。
