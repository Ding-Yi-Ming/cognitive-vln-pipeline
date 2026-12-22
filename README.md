# Cognitive-VLN

[静态地图与导航历史实验报告](reports/navigation/README.md)汇总历次训练的成功率、静态评测和错误分析。

当前仓库只有一套建图与导航实现，按功能组织：`cognitive_vln/mapping/` 负责传感器采集、几何建图和环境探索，`cognitive_vln/semantic/` 负责语义地图审核、地标检索与闭环导航，`cognitive_vln/pipeline/` 保存共享算法。统一入口为 `python -m cognitive_vln.cli`（或 `cognitive-vln`）。任务整合建图采用新的采集与冻结协议；旧采集和地图必须在对应 Git 历史版本下使用。

当前唯一研究协议：R2R-CE 官方仿真设置、固定任务中的联合导航与语义建图、最后一次全局补漏、冻结后的统一证据地图导航（当前默认仅使用冻结地图；实验性现场增量感知可独立恢复）。旧实验入口和历史场景专用复核文件不再提供。

详细要求：[当前建图协议](docs/mapping.md)。唯一仓库默认配置：[configs/main.json](configs/main.json)。

## Unified GPT Mapping Agent（新架构开发中）

正式建图入口 `map` 使用一个 MappingRun、一个 MapAgent 和一个共享 MapKnowledgeState。GPT 自主选择目标、判断证据是否充分、决定何时更新地图。每轮只要求提交 `navigation`，其他信息按需填写。程序负责采集、视角去重、路径规划、运动安全和证据校验，世界坐标与几何连接必须由实测数据支持。原有传感器采集、安全路径执行、SAM 3.1（45 核心 + 195 扩展类别）、MaskClustering、3D 实例融合及 Qwen 审核继续保留。

Region 与 Portal 使用统一空间理解请求。实际相机位置决定区域证据和分区种子；Portal 位置由 RGB-D 反投影计算，独立验证像素投影残差、深度稳定性、两侧相机及几何连接。空间审核失败返回结构化 repair，不静默切换旧审核器。

状态仓库记录实际运动结果、证据、工具事件和版本化语义结果。正式 Schema 7 冻结入口从已验证的状态载荷导出 `map.json` 和 `freeze_manifest.json`。阈值为尚未标定的开发初值。

任务执行期间，原有高频安全运动与采集持续运行；执行器沿已确认路线前进，遇到新证据、主动暂停、到达或失败时交回 GPT 判断。GPT 可以移动、补看、回看历史图像、请求感知或单独更新地图，相关结果写回共享状态。非最终任务 STOP 后直接进入下一任务；全部任务结束后仅进行一次全局覆盖，随后进行全图一致性审核和冻结。

当前房间探索协议将任务中的 GPT 区域、入口、关系、实体关联与房间充分性决策写入带证据与稳定 ID 的工作状态。最终空间阶段优先复用在线语义种子、确定性分区和 RGB-D 入口验证；无可用在线语义的物理 scope 才请求针对性审核。已知种子冲突会阻塞而非重跑全图。在线实例与最终实例按精确掩膜观测生成 lineage；在线/离线 SAM 使用 Evidence × Artifact × Detector × Category 账本，成功空检测同样可复用；原始掩膜先持久化，离线补缺失 Core45 后独立全局融合。独立审核按掩膜、模型、提示与证据 fingerprint 复用。完整跨场景去重及真实场景回归仍需实验验证。

GPT 需要评估房间时选择 `continue / sufficient / blocked`。事件本身不要求提交评估。房间知识、待解决 gap、观察证据和探索历史由共享状态日志持久化；任务结束未完成的房间标为 partial，不启动每任务局部补图。可选观察点包括已验证的路点和当前地图上连通的可达点。解决疑问还需要新证据。最终 `map.json` 的 `semantic.room_knowledge` 与 `freeze_manifest.json` 保留 partial/blocked 房间审计，语义充分性不是通行或门户几何认证。自动测试仅覆盖 CPU、模拟感知与状态逻辑，不替代 Habitat/GPU/真实 GPT 实验。

## 环境和资源

仿真使用 Python 3.9、Habitat-Sim 0.3.3 headless EGL 和 NumPy 1.26.4。Qwen 与独立文本编码器使用 Python 3.12 模型环境、PyTorch 2.8.0 和 Transformers 5.4.0。SAM 3.1 使用独立的 Python 3.12 环境。Qwen 和 SAM 在 CUDA 上运行，文本编码器在 CPU 上运行。

```bash
scripts/setup_env.sh sim
scripts/setup_env.sh model
scripts/setup_env.sh sam31
.sam31/bin/hf auth login
scripts/download_models.sh
```

### 静态地图编码器

[StaticMap-512 S1](docs/static_map.md) 在节点向量中保留坐标和邻居特征，在区域向量中增加接近点位置和通行关系。历史对照 V3 是 [R6](reports/navigation/r6/) 使用的区域地图编码器。U3、A1 和 A2 均冻结其第 22 轮权重，每个区域提供一条内容记录和一条拓扑记录，各为 512 维。

[精简导航策略](docs/map_point_policy.md) 结合指令、位姿和历史，用三轮注意力读取整栋楼。A2 在每层分别查询区域内容和拓扑，再按区域权重汇聚成员信息。路线预测保留 [A1](reports/navigation/v3-a1/) 的区域和几何中心联合打分。所有候选共享查询结果，独立判断 STOP。无区域对照见 [U2](reports/navigation/flat/对照说明.md)。

### 官方训练地图转换（独立离线数据准备）

使用 Matterport3D 官方 HOUSE 和 NavMesh，生成 61 栋训练图和隔离的 11 栋验证、18 栋测试参考图。该入口只用于静态地图训练与保真评测，不进入自主建图或无真值评测流程。完整命令和限制见 [官方训练地图转换](docs/official_training_map.md)。

### 官方场景与任务资源

场景只从 Matterport3D / Habitat 官方渠道获取，不使用其他 VLN 项目的场景包、镜像、修改版网格或任务数据。默认仍使用 Habitat 发布的 `17DRP5sb8fy` 官方示例；以下脚本直接从官方地址下载并校验固定 SHA-256，按现有 `configs/main.json` 的路径安装原始 GLB、NavMesh、HOUSE、语义 PLY 和官方场景配置：

```bash
python3 scripts/prepare_official_mp3d.py
```

完整 MP3D（包括 `VVfe2KiqLaN`）需通过 [Matterport3D 官方项目](https://niessner.github.io/Matterport/) 签署数据使用协议并获得官方 `download_mp.py`，然后按 [Habitat 官方数据说明](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset) 下载授权的 Habitat 格式场景包：

```bash
python2.7 /path/to/download_mp.py --task habitat -o data/mp3d_download
# 使用官方脚本下载的 mp3d_habitat.zip 的实际位置；也可省略 --scene 导入全部场景。
python3 scripts/prepare_official_mp3d.py --official-archive /path/to/mp3d_habitat.zip --scene VVfe2KiqLaN
```

完整授权包默认安装到 `data/scene_datasets/mp3d/<scene>/<scene>.glb` 等路径；运行其他场景时在 `configs/main.json` 中对应调整 `scene_root` 为 `data/scene_datasets`、`scene` 为 `mp3d/<scene>/<scene>.glb`，并保持官方任务划分一致。安装时输出场景资源 SHA-256，保留官方原始字节；已存在且不同的文件会拒绝覆盖，使用独立根目录避免混用。授权包归属由下载者确认，脚本不能验证任意本地 ZIP 的发布来源。官方示例仅含一个场景，并非完整数据集。不要将第三方提供的现存资源改名冒充官方资源。

任务指令及参考轨迹只从 [R2R-CE 官方数据页](https://jacobkrantz.github.io/vlnce/data) 获取，按 `configs/main.json` 放置 v1-3 `train.json.gz` 和预处理版 `train_gt.json.gz`。官方语义标注仅作为仿真资源保留，建图不读取真值标签。已有环境及权重可复用；场景资产需确认官方来源。纹理转换脚本只用于独立诊断，不属于正式评测资源准备。

## 唯一运行入口

主配置 `configs/main.json` 默认使用 GPT-6.1 Terra 执行按指令导航和实例 GPT 审核。区域划分、区域边界和物体区域归属判断使用 `review.region_model` 配置的 GPT-6.2 Sol（medium）。任务途中触发的联合认知支持和最后的全局补图使用 `teacher.mapping_supplement` 配置的 GPT-6.2 Sol（medium）。API 模式需要设置 `MAP_LLM_API_KEY`，可用 `MAP_LLM_BASE_URL` 指定服务端。`MAP_LLM_MODEL` 可覆盖普通建图决策和常规复核的默认模型，地标 GPT 复核的模型由 `instance_labeling.landmark_gpt_model` 指定。通过 Codex 建图时，将 `MAP_LLM_INTERACTIVE_DIR` 设为本次运行的请求目录，并启动下文的审核进程。

```bash
SIM=.sim/bin/python
ROOT=artifacts/current
# 5 条任务内联合导航与建图 → 最终全图补漏 → 全图一致性复核与冻结
$SIM -m cognitive_vln.cli map --output "$ROOT"
# 冻结后独立评测 20 条留出任务
$SIM -m cognitive_vln.cli evaluate --map "$ROOT/map/map.json" --output "$ROOT/eval/9B-map-only" \
  --weights models/Qwen3.5-9B --navigation-policy map_only
# 可选：仅在地图冻结后独立对照官方 NavMesh（结果不参与建图）
$SIM -m cognitive_vln.cli reference-audit --map "$ROOT/map/map.json" \
  --navmesh data/mp3d_example/scenes/mp3d/17DRP5sb8fy/17DRP5sb8fy.navmesh \
  --output "$ROOT/reference_audit.json"
```

新版建图默认同时采集前/左/后/右四向 RGB-D、四个 90° 仿真距离扇区（近似 MID-360 的 360°视场）和四向朝下的短距深度，用实际地面支撑、雷达命中、净空、落差和移动反馈统一计算通行性。只有建图额外使用这些传感器，评测仍沿用原前向相机；这是额外传感器的预建图协议，不是标准 RGB-D-only VLN。Habitat 使用仿真真值位姿，不声称运行了真实 SLAM 或模拟了 MID-360 的非重复扫描、IMU 和噪声。最终全局补图由 GPT 选择观察位置和优先级。程序提供可达性、预估收益、历史尝试与实测反馈，并自动执行安全路径。采集阶段可按需启动 SAM 3.1，预算和缓存独立记录；危险边界由 RGB-D、距离回波、地面支撑及运动证据构建，大块近黑且零深度的连通区域使用已有支撑边界投影。明显真实水面和落地玻璃保留 GPT 原始观测安全标注及几何验证，不能保证检出所有透明或反射表面。离线 SAM 3.1 物品分割与 Qwen/GPT 实例审核不变。地图只显示可通行、阻断、未知。楼梯/坡道使用 RGB-D 和距离端点的局部地面高度、连续支撑及净空检查，允许原生 0.25 m 前进（参考 Habitat 默认 0.20 m 跨步、45° 坡度限制），每步重新观测；只有真实运动确认跨层边。正式导航复用实走三维路径，保留实时碰撞与危险区域约束。连续实走楼梯/坡道的上下端强制生成配对决策锚点，双向路线存于 geometry.elevation_connectors，地图冻结和评测均检查两端及正反路径，小模型候选包含上升/下降方向和高度差。当前 v8 将与真实地面锚点相接、具有足够连通零深度像素的大块地面缺失区域，在单次观测中直接投影为不可通行区域（不仅是约 0.30 m 的边缘）；逐格反投影验证朝下、有效距离 5 m 内的实际零深度像素，不补齐未观测范围。小缺失仍使用 v7 短轮廓/多位置证据。真实地面、可跨越台阶及实走轨迹优先；全黑无锚点、黑色纹理、缺失墙面/天花板不自动封闭通路。全局补图优先尚未检查的高信息量边界，提供多个已验证的安全观测点；存在实测地面/障碍冲突且障碍另一侧有未连通候选地面时安排复查，而不是自动清除障碍。已经连通的普通高低起伏不再作为强制补图目标，真实楼梯探索保留。v8 capture 可离线重放；旧 v4 缺少向下原始深度，v5/v6/v7 在线覆盖摘要采用旧算法，正式建图请使用新输出目录采集，避免在线/离线审计不一致（mapping_evidence_protocol=range_visible_ground_regions_v8）。楼梯连接协议仍为 walked_elevation_connectors_v1。可用 `map --resume --output "$ROOT"` 继续新版既定任务序列或处理已采集数据的后续建图阶段，不新选任务、不覆盖已冻结地图。旧中间地图若缺少新版实例融合标记，使用同一采集数据在 `geometry_current` 中重建，不覆盖旧产物。若最终全局探索因无有效回波、不可安全接近的边界或动作预算受限而结束，但已确认导航图连通、真实访问点均已连接且通过几何验证，则允许导出覆盖不完整的地图（coverage_status=partial），未知格仍不可通行；真实几何/协议错误或 GPT 复核提出实际安全复查时仍不冻结。如需单独运行无分割对照，可加 `--no-detector`；评测可通过 `--weights` 指定小模型权重、`--modes full` 或 `--modes compact` 指定当前证据输入格式。官方参数、种子、探索预算等由同一配置管理。

建图的两个采集阶段（任务内联合建图、最终全局补图）都支持目标点级导航：GPT 可用 `target_id` 选择当轮提供的路点或边界接近点，也可用 `NAVIGATE_TO_MAP_POINT` 在当前图层点选目的地。程序沿已确认的连通单元图规划路径（候选点 Dijkstra、单目标 A*），每次真实位移后更新证据并重规划，沿途继续采集各传感器及必要的任务路线观测；新障碍、未知区域和预算仍受原有安全条件限制。GPT 可设置 `observe_after_m` 在途中主动停下观察。到达路点后仍由 GPT 判断是否完成任务。 每个 0.25m 前进动作前都融合当前位置的周围观测并检查缺口，必要时在原地自动补视角（无需额外 GPT 调用），到达下一位置也立即检查，包括任务终点；不再每隔 1.5m 才检查。排除不可见、遮挡和无回波造成的未知区域，不能把局部视野已检查等同于整个房间已完整建图。日志 `route_station_checks` 记录实际采集视角、有效深度与剩余未知方向；任务内可安排预算受限的安全观察；任务 STOP 后不再安排局部补图，最后一次全局补图仍独立执行。四向相机属于建图阶段的额外仿真传感器，实机单相机需要相应转动或额外摄像头；正式评测保持原前向传感器。新版本改变采集配置，需新建输出目录。决策日志记录目标坐标/层、实际动作数、重规划次数、到达状态和失败原因。默认最多提供 18 个普通路点，另列所有可安全接近的边界；不能使用未提供坐标或跨越未验证的高度层。


## Sol 纯文本导航对照

`evaluate-sol` 使用 GPT-6.2 Sol medium，在冻结地图上评测配置中该场景的全部指令，包含与建图轨迹重合的指令。报告留出集结果时应按轨迹单独统计。通过 Codex 运行时，先按下文“Codex 审核配置”启动同一请求目录的审核进程。

```bash
.sim/bin/python -m cognitive_vln.cli evaluate-sol --config "$CONFIG" \
  --map "$ROOT/map/map.json" --output "$ROOT/eval/sol-routes"
```

Sol 每步收到完整地标表、出入口及其连接状态、全部高层节点和附近节点，以及实际移动历史。模型自行选点和停止，底层沿经验证的路径行走。请求不含 RGB、参考轨迹或目标坐标。移动后若没有可验证的后续路径，Sol 仍可根据当前位置和已走路线选择停止或报告受阻。受阻不会自动算作到达。

`configs/gpt_only.json` 开启 `mapping.directional_bindings`。同一个地标保留一个身份和主接近点。系统依据建图时的 RGB-D 观测，在同层、同区域的可停靠节点上验证其他接近方向，按角度和间距去除冗余。已有高层接近点未覆盖物体另一侧时，可将该侧站位加入高层图。点地标保持原定位方式。旧冻结地图可用下列命令生成独立副本，需要能读取原采集目录中的深度数据。

```bash
.sim/bin/python -m cognitive_vln.cli rebind-directions \
  --map "$ROOT/map/map.json" --output "$ROOT/directional"
.sim/bin/python -m cognitive_vln.cli evaluate-sol --config "$CONFIG" \
  --map "$ROOT/directional/map.json" --output "$ROOT/eval/sol-directional"
```

可用 `--views` 指定同批审核生成的 `instance_labels/directional-views.json`，或同时指定 `--reviewed` 去重前已审核的物体字典及 `--within` 对应的同来源去重记录。仅对同类且具有表面覆盖证据的同源实例继承观测。新站位还要通过独立的深度视线验证。输出的 `directional-bindings.json` 记录新增位置、方向分组和提升为高层节点的站位。

`evaluate-sol` 自动识别多方向地图。使用 `sol_directional_approaches_v2` 时，每个确认实例最多附一条已保留的视觉审核描述 `cue`。节点的 `near_side_m` 按物体 ID 给出相对物体的方位和估计水平间距，单位为米，地图北向为 −Z，东向为 +X。标有 `partial` 的局部物体使用 `patch_side_m`，距离只对应可见片段。

`bearing` 指向目的地，`travel` 描述平滑后的候选行走路线。图上的跨区顺序与实际行走可能不同。历史中的 `side_trace` 记录实际运动相对物体观测范围的方位变化，`near_openings` 只记录靠近开口的最小距离，确认穿越仍使用 `cross_portal`。候选集合及运动控制不变。旧地图沿用原版路线描述。切换评测版本时请使用新输出目录，避免混用不同版本的轨迹。

可用 `--shards N --shard I` 分进程运行，编号从 0 到 N−1，所有进程共用同一输出目录。全部完成后用相同参数去掉分片选项，添加 `--summarize-only` 汇总。中断后沿用同一输入和输出目录可跳过已完成的指令，换地图或配置时请使用新目录。

## 实机 MID-360 + RGB-D + SLAM

实机采用成熟的 [RTAB-Map ROS2](https://github.com/introlab/rtabmap_ros/tree/ros2)，而非在 Python 中自研 SLAM。已有 Livox MID-360 驱动输出 PointCloud2、RealSense 对齐 RGB-D、时间同步及标定 TF 后，按实际话题设置环境变量，运行 `scripts/rtabmap_mid360.sh`（可选已有 FAST-LIO2 里程计）。另开终端执行：

```bash
python -m cognitive_vln.mapping.ros_slam --base-frame "$BASE_FRAME" \
  --radius "$ROBOT_RADIUS_WITH_MARGIN_M" --height "$ROBOT_HEIGHT_M" \
  --output artifacts/robot/traversability.json
```

程序消费 RTAB-Map 的优化后 `cloud_ground` 和 `cloud_obstacles`、同时间戳的 SLAM TF，重新计算当前楼层机器人中心通行地图并发布 `/cognitive_vln/traversability`（0/100/-1）。ROS 实机接口和仿真采集分别运行；实机不依赖 Habitat/NavMesh。实际雷达话题、TF、机身尺寸需实测配置，ROS2 运行及硬件数据验证仍需在机器人上进行。详见 [当前建图协议](docs/mapping.md#实机-rtab-map)。

## 9B 地图隔离实验（当前默认）

使用同一张冻结地图、同一任务清单和相同的 compact 输入格式对比两组。将 `CONFIG` 指向对应官方数据划分的配置，分别运行 train 和 val_seen。

```bash
for POLICY in map_only extended; do
  .sim/bin/python -m cognitive_vln.cli evaluate --config "$CONFIG" \
    --map "$ROOT/map/map.json" --output "$ROOT/eval/$SPLIT/$POLICY" \
    --weights models/Qwen3.5-9B --modes compact --all-scene-tasks --navigation-policy "$POLICY"
done
```

`--all-scene-tasks` 纳入当前划分该场景的每条官方指令。评测协议单独记录训练划分中与制图任务重合的 episode ID。


### SAM 3.1 语义建图

从零建图使用 SAM 3.1 识别水域和玻璃。离线物体层以同一模型对已采集位姿的原生 RGB 画面做文本概念分割，使用固定 Core 45 类、0.50 置信度阈值和 40 cm 同类 RGB-D 实例合并。GPT 根据实际画面标注空间区域，复核有风险的物品与安全边界。固定类别、视角和掩码审计保存在建图输出中。

`rebuild-map` 允许基于同场景已有深度采集重建几何及物体层，并运行 GPT 最终复核。`replay-objects` 仅重建区域中的物体层，支持选择 `--vocabulary-tier full`。两者均使用 SAM 3.1。详见 [SAM 3.1 配置](docs/mapping.md#sam-31-语义建图与物品层重放)。

### 稀疏高层地标与局部接近点

新冻结图记录 `source.landmark_hierarchy_protocol=region_landmark_local_approaches_v1`。固定词库的当前地图自动记录 `source.core_landmark_policy=core_vocabulary_reliable_landmarks_v1`：核心 45 类物品在可靠多视角定位或 GPT 确认后成为 `global_landmark`；有高风险标记的物品需先通过 GPT 复核，其他物品保留为 `local_object`。完整物品词库不删除，区域命名仍由 GPT 开放标注。历史混合标注地图保留原有角色逻辑。每个重要地标选一个主接近点。稀疏高层图先确定区域代表点、拓扑关键点、门口和区域跨界节点、楼梯配对锚点，再添加核心物品节点和已启用的方向接近点。物品重放保留原高层图已记录的非物品锚点（旧图没有节点来源时恢复可明确识别的非物品锚点，并按当前几何规则重建共享锚点）；只替换物品地标，不因物品改变而移动几何覆盖点。高层图通过 decision_graph.base_nodes 和 object_nodes 记录两类锚点，可以重叠。原始几何及物体接近点不删减。每个有接近点的局部物体关联一个已有的粗导航代理节点，这不是物体到达位置。

仅在新协议图的默认 map_only 评测中，非代表性物体接近点在当前机器人到该点的已验证最短路不超过 2.3m 时才进入候选及局部证据；可在 evidence.local_object_activation_m 调整。远处指令明确提到的物体只通过粗导航代理提示其所属区域，不作为到达证据。高层路径不附带远处局部物体事件。原始图及旧地图评测兼容，不重新启用 MiniLM、SCAN 或实时语义模块；9B 原始 logits、STOP 和底层安全条件保持不变。


`evaluate --navigation-policy map_only` 为默认策略。保留所有新版离线建图功能和地图数据，不改写冻结图；导航阶段采用有序指令地标检索、候选分组、五部分文本证据、近期执行历史及 Qwen 原始 logit argmax。完整指令仅做一次地图词表与别名的有序短语匹配，不截取最后一句；每次决策以已验证图路径距离排序同一地标的候选，对未经过地标按指令顺序和可达距离的序位共同排序；保留既有拓扑、区域网关及靠后地标的独立候选名额，避免任务检索挤占通行候选。实际经过的地标仅降低检索优先级，仍可作为备选，不作为任务完成判定。每次决策日志的 `target_retrieval` 记录匹配顺序、路径经过状态与候选检索顺序，不增加模型输入。关闭 MiniLM、SCAN、实时 SAM 3.1 语义叠加及新版视觉决策（仍使用实际 RGB-D 做底层安全避障）。当前三维路线执行和安全校验保留，因而这不是对历史运行时代码逐字节回退。不存在硬编码任务完成、STOP 掩码或参考路径辅助决策。

使用同一 9B 权重、两种证据形式、地图中的原始划分和相同评测配置分别对比历史 schema 3 和日志中的 schema 7 冻结地图。历史单层图没有现行楼梯锚点协议，只能明确加 `--allow-legacy-flat-map` 使用，且仍须满足 GPT 复核、参考无关、传感器连通和原始传感器配置约束。请使用原环境中可访问的 capture_root（含 split.json/config.json）。输出目录独立，protocol.json、summary.json、episode 日志记录 navigation_policy；不得混用历史结果。

```bash
# OLD_MAP、NEW_MAP 指向两次日志对应的原始冻结 map.json；不要重新建图。
$SIM -m cognitive_vln.cli evaluate --map "$OLD_MAP" --output artifacts/isolation_old_9B \
  --weights models/Qwen3.5-9B --navigation-policy map_only --allow-legacy-flat-map --modes full compact
$SIM -m cognitive_vln.cli evaluate --map "$NEW_MAP" --output artifacts/isolation_new_9B \
  --weights models/Qwen3.5-9B --navigation-policy map_only --allow-legacy-flat-map --modes full compact
```

将 `--navigation-policy extended` 指定到合规的当前 schema 7 地图，即可恢复原先的 MiniLM、SCAN、实时增量感知和视觉决策。下一步先比较两张冻结地图，再逐项改区域/地标/高层图，不将新模块重新引入本轮因果比较。

### 超轻量学习式候选节点（独立实验选项）

`--candidate-ranker` 启用官方预训练 `cross-encoder/ettin-reranker-17m-v1`（2026-05）的量化 CPU ONNX 骨干和原始分类头，不微调、不调用 GPT。它对当前位姿下全部通过既有路径安全校验、距离范围的可达图节点进行任务/路径文本相关性打分，在人工语义分组和单方向 3 个候选上限之前直接取得最多 8 个移动选项。底层节点可临时候选但不修改地图或提升图节点层级。旧目标检索仍服务于证据可信度和分辨率，Qwen 决策（仅当前 RGB）、STOP/REPLAN 和执行不变。排序分数不作为最终模型决策权重。REPLAN 优先提供未给出的候选。此模式仍为实验，未证明零样本空间/顺序理解或闭环成功率。

```bash
# 使用原评测的 sim Python（CPU ranker 不需要安装 torch）
$SIM -m pip install -r requirements-candidate-ranker.txt
$SIM scripts/download_candidate_ranker.py
$SIM -m cognitive_vln.cli evaluate --config "$CONFIG" --map "$NEW_MAP" \
  --output artifacts/ettin_17m_9B --weights models/Qwen3.5-9B \
  --navigation-policy map_only --candidate-ranker models/ettin-reranker-17m-v1 \
  --modes compact --all-scene-tasks
# 也可在没有 Habitat/9B 时用历史归档做初始位姿的离线候选比较，不能计算 SR/SPL：
$SIM scripts/replay_candidate_ranker.py --archive "$EVAL_ZIP" \
  --model-dir models/ettin-reranker-17m-v1 --output artifacts/ettin_initial_pose.json
```

`protocol.json` 记录模型 revision、所有权重文件哈希和 CPU 推理设置；每次决策 `candidate_ranking` 记录整个池的节点、模型原始分数、文本、入选标记、推理耗时。省略参数即使用原规则模式。模型下载脚本固定官方 revision，ONNX AVX2 量化文件适用于支持 AVX2 的 CPU；不兼容平台需另做后端适配。

### 区域名称与区分属性分离

新图记录 `source.region_naming_protocol=atomic_region_names_v1`。区域名称始终等于简短的开放词表功能类别（例如 kitchen、bedroom、living room，也允许新的常规功能类别）；不能拼接颜色、大小、家具或位置描述，不能用 mixed functional area 等笼统类别代替实际分区。功能无法确认时名称只为 room/area/space，已观察的 1–3 个区分特征单独存入 features。同名独立区域通过 region ID 区分。默认 map_only 只为当前、候选、局部拓扑、近期历史和相关连接涉及的区域提供独立特征索引：未知功能或同名区域保留区分特征，普通单一功能区按指令相关性提供特征，不将其作为物体节点。旧冻结地图不改写；生成或重新细分的新图采用新协议。

### 自适应子指令补充候选（独立实验，保留原规则全部候选）

`--candidate-supplement` 使用 Blink-8M INT8（约 7.68M 参数）为子指令检索额外候选，不替换规则选择。每个子指令根据模型分数分布提出 0/1/多个点；不凑满 8、不限定每个子指令一个点。不更改原始规则候选顺序、路径、动作字母或 STOP/REPLAN；新增候选去重并追加。当前 A–P 接口最多 16 个动作（含 STOP/REPLAN），仅在容量不足时截取补充列表。补充推理失败回退原规则并记录错误。最终 Qwen 原始 logit 决策不变，地图、当前 RGB 和执行策略不变。`--candidate-ranker` 是早期纯模型替换消融，与补充模式互斥。

```bash
$SIM -m pip install -r requirements-candidate-benchmark.txt
$SIM scripts/download_candidate_ranker.py --model blink
$SIM -m cognitive_vln.cli evaluate --config "$CONFIG" --map "$NEW_MAP" \
  --output artifacts/blink_adaptive_9B --weights models/Qwen3.5-9B \
  --navigation-policy map_only --candidate-supplement models/comparison/blink-8m-int8 \
  --modes compact --all-scene-tasks
# 验收：同地图、相同任务；SR@3m 和 SR@0.75m 的任何历史成功任务退化均失败。
$SIM scripts/check_candidate_regression.py --baseline "$EVAL_ZIP" --new artifacts/blink_adaptive_9B
```

当前恢复最初的路径级 Blink 补充协议 `tiny_adaptive_clause_supplement_v2`：对真实可达路线的方向、距离、目标区域、可信地标和沿途事件按子指令打分，保留相对峰值 0.15 分数带，首段、末段、中段轮流补充。只按真实节点 ID 去重，不再使用独立原子语义召回、历史完成区域降级、距离聚类、固定 12 项/4 个补点预算或重新排序原选项。仅对可信实体在已有同房间、同楼层且视觉验证的接近点中选择更近的主绑定，不新增几何点；未确认实体沿用历史指令相关低置信度线索机制，不升级为可信。恢复历史 map-only Qwen 提示词及执行历史协议，STOP 仍由 Qwen 一次评分直接决定。后续等价的几何/执行效率优化和建图更新保留。官方终点覆盖仅在导航结束后统计，不参与选点。

原规则候选保留仅意味着同状态下旧动作仍可选择，不能保证新增候选不改变 Qwen 决策。默认不启用，须用同地图、同模型和同任务闭环对照验证。实验见 [自适应候选对照](docs/adaptive_candidate_supplement.md)。

支持 `--candidate-supplement-model potion-2m|potion-4m|blink-8m-int8|ettin-17m`，`--candidate-supplement-strategy full|clauses` 和 `--candidate-supplement-gap`。当前单组冻结图试验固定 Blink-8M、子指令检索、阈值 0.15；A100 评测与逐任务验收见 [冻结地图实验](docs/frozen_candidate_ablation.md)。

### GPT 区域原子化与独立消融

默认 `map` 和 `rebuild-map` 在物体 GPT 复核前执行全局 GPT 语义区域划分（不重新运动）。几何连通分量只是复核范围，不是语义房间，不使用净空分水岭预先限制语义边界。GPT 对照真实多视角图像、观测站点和已验证通行图，提出自然房间/较大的独立功能区及可选父子关系。普通卧室不按家具细分；实际卧室套间可包含主卧室、卫生间、阳台等可达、空间充足的子区域。可选子区域默认至少 4 个导航节点和 1.5 m² 已验证通行面积；同一物理范围有多个区域时普通叶子至少 2 个导航节点。程序基于 GPT 引用的内部观测站点，在已验证通行格点和边上按纯测地距离分配所有格点，验证独占覆盖、叶子和父区域内部连通、区域间双向通行、每个叶子的高级代表节点。父区域仅聚合子区域并复用代表点，不新增物理节点或重复归属。拒绝有冲突、断裂或过细的提案并请求修正；无有效方案时不静默回退。区域名字是开放词汇短类别，特征分离。物体复核不再改写区域类别或边界。旧分水岭仅通过 `--skip-region-refinement` 用作消融对照；冻结 schema 7 图可用独立的 `refine-regions` 重新做全局区域划分（要求原始 RGB），不重新采集或检测。旧局部区域实验保留为 `refine-regions --within-parent`。

```bash
# NEW_MAP 指向原始冻结 map.json；使用原始 capture（必须含 RGB、frames、teacher traces）
$SIM -m cognitive_vln.cli refine-regions --map "$NEW_MAP" --output artifacts/region_atomic_9B
# 对历史单层地图，评测明确使用兼容开关；当前完整新版地图不需要该开关。
$SIM -m cognitive_vln.cli evaluate --map artifacts/region_atomic_9B/map.json \
  --output artifacts/region_atomic_9B/eval --weights models/Qwen3.5-9B \
  --navigation-policy map_only --allow-legacy-flat-map --modes full compact
```

发现原采集位置无法访问时可用 `--capture /path/to/original/capture` 指定移动后的原文件；帧清单和教师日志哈希必须一致。新图及区域细分图冻结和评测时均验证区域节点归属、实际双向跨区边与语义连接的一致性及区域图连通，输出 `region_connectivity_audit.json`。没有门实体时仍将真实几何连接作为 `verified passage` 提供给 map_only（历史未迁移图保留旧证据接口供复现实验）。没有新的视觉证据不生成新语义边界；GPT 提议被几何检查拒绝时保留原区域并记录原因。


冻结地图使用 schema 7：全局 GPT 语义区域划分与可选区域层级、自适应跨视角实例融合、原子化语义（短房间类别、可见特征、物体类别及按需属性）、运行时动态组合路径证据。取消独立 GPT 自由文本语义记忆；已有 schema 5/6 冻结图需重新复核生成新版地图。在可选的 extended 策略下，任务相关实时感知启用，按位移/视角低频运行 SAM 3.1，持续检测完整指令检索出的所有相关物体，不因已有同类实例停止。使用实际 RGB-D 三维支持与冻结地图、任务内已发现实例去重；不同位置的新实例保留独立 ID，优先关联已有可达接近点，否则仅在已验证可通行地面且可安全连入现有图时新增临时接近节点与双向边。冻结地图不变。实时 SAM 接收指令检索得到的物品候选提示词。详见上述协议。

在 extended 策略下，运行时 **Qwen 只进行多模态候选字母 raw-logit argmax（含 STOP），不再生成指令解析、任务进度或任何文本**。独立的 CPU 文本编码器 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)（约 22.7M 参数、384 维）预编码冻结地图中的类别、别名、属性、已验证接近位置，以及 SAM 3.1 的实时物品提示词表。每条原始指令仅初始化一次短语向量检索，使用余弦相似度和完整名称匹配，按位置、候选路线及历史选择有限地图证据；最后匹配到的地标只作为原有候选检索的软目的地提示，不是解析得到的真实终点，更不是 STOP 条件。编码器同时匹配 SAM 3.1 现场检测标签，结合真实 RGB-D 与既有或经验证新增的可达接近点保留单次未确认观测；语义相似不是实例身份或属性证据。地图和词表都不含目标时仍保留完整指令和视觉，不保证触发补检；无匹配时不强行构造查询。脚本会下载固定版本的 MiniLM 权重，不需要额外安装 sentence-transformers。模型缺失时明确报错，不会回退到 Qwen 文本生成。

extended 策略按真实执行记录维护近期历史和有界采样的早期历史。每轮小模型仅调用一次，仅观察当前 RGB，不检索、不拼接、不输入历史建图图像（历史建图观测仍可供离线建图与复核使用）。候选分组和 STOP 政策不变；运动和转向中的真实观测均可触发间隔检测，只有新增可达语义实例/接近点才提前结束宏动作以重新决策。默认相邻检测位移间隔约 0.75m 或视角变化约 30°，不逐帧调用。日志分别记录 Qwen 打分（零生成 token）、文本检索命中及 encoder 的调用、token、耗时，并保存编码器权重哈希、索引初始化、实例去重、临时节点与连接边的日志。此改动不改变地图 schema 7，无需重建已经合规的地图；评测请使用新输出目录。

离线测试：`python -m pip install -e '.[test]'` 后执行 `python -m pytest -q`。本项目不将实际数据、模型、运行产物或凭据提交到 Git。



### 建图时间与 GPT token 日志

`map`、`rebuild-map`、`replay-objects`、`refine-regions` 命令自动在本次输出目录记录：
- `performance.json`：当前调用总墙钟时间（秒），阶段耗时（含子阶段和去重后的独占耗时），GPT 按阶段汇总的真实输入/输出/总 token、缓存输入 token、推理 token（若服务返回）、调用次数、应用缓存命中、API 耗时与交互等待时间。
- `performance.jsonl`：执行过程中实时追加的阶段起止、每次 GPT 请求结果/缓存命中和详细计时。异常或 Ctrl-C 退出时也保存已完成的统计；强制杀死进程时可看已落盘事件。
- `performance_runs.jsonl`：每次调用的最终汇总，恢复建图会生成新 run_id，不把既往请求重复算入当前调用。完整历史可按 run_id 区分。
- 原有 `teacher_calls.jsonl`、`mapping_timings.json`、`construction.json` 等继续保留。

API token 使用服务返回的 usage，不按文字长度估算。应用缓存命中不产生新模型 token；服务端 prompt cache 则仍计入输入 token 并单独报告 cached_input_tokens。未知值标记 null，known_* 为有数据部分之和。推理 token 是输出 token 的子集，不再累加。交互 Codex 模式可以在 request.json 指定的 usage_path 写入 `{"call": 1, "usage": {"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 80}}`（call 必须匹配实际请求，在 response.json 前写入）；若外部驱动未提供实测 usage，该次 token 为未知而非零。交互等待时间包括外部处理、工具、调度和人工等待，不等同于 GPT 纯推理耗时。本统计不改变 GPT prompt 或建图策略，也不统计在线小模型。


## SAM 3.1 混合分割与实例语义复核

默认 `mapping.sam31_mode=hybrid`，SAM 3.1 文本提示分割优先保留完整物品掩膜，
视觉点网格自动分割补充其他候选；跨模式 IoU ≥ 0.75 时优先文本掩膜，
不能仅因小掩膜包含在大掩膜中就删除（例如独立抱枕）。两路掩膜全部经过
RGB-D 真实测量表面预融合。默认使用 `instance_labeling.landmark_reviewer=qwen_then_gpt`，
先由 Qwen3.8-27B 审核融合候选的类别、掩膜和实例独立性并检查跨类别冲突，再由 GPT 按既有风险规则复核，执行原有观测修复、混合恢复及几何归并。
审计分别记录 Qwen 和 GPT 的审核结果。
复核保留原始上下文和背景弱化的目标裁剪图，结构表面和非独立零件不进入物品层。
不指定 `--label-model` 时默认 Qwen3.8-27B + GPT；指定 `--label-model Qwen3.5-9B` 可更换本地预审模型。
保留旧文本提示基线 `--sam31-mode text`、纯自动分割 + VLM 对照 `--sam31-mode automatic`，不需要 SAM2。GPU 运行尚需实际验证。

### Codex 审核配置

主配置和 GPT-only 配置使用同一套 Terra / Sol 切换规则。如需跳过 Qwen 实例预审，为 `map` 指定 `--config configs/gpt_only.json`。设置 `MAP_LLM_INTERACTIVE_DIR` 后，在同一 tmux 会话的独立窗口运行以下命令，使用建图进程的同一个请求目录。审核进程根据各请求的模型和推理级别启动独立 Codex 会话，并写入对应的 `response.json`。

```bash
.sim/bin/python -m cognitive_vln.codex_reviewer --inbox "$MAP_LLM_INTERACTIVE_DIR"
```

### 用 Qoder CLI 运行在线任务

使用 `qodercli --list-models` 确认账号可选 `Kimi-K3.1-Pro`。`configs/qoder_kimi.json` 将导航和途中补充观测固定到 Qoder 的 `Kimi-K3.1-Pro`，推理档为 `max`。下面两个窗口均在仓库根目录运行，每次实验使用独立的请求目录和输出目录。

```bash
# 窗口一
.sim/bin/python -m cognitive_vln.codex_reviewer --inbox artifacts/qoder-kimi/inbox --qoder-model Kimi-K3.1-Pro --workers 1
# 窗口二
MAP_LLM_INTERACTIVE_DIR="$PWD/artifacts/qoder-kimi/inbox" .sim/bin/python -m cognitive_vln.cli map \
  --config configs/qoder_kimi.json --output artifacts/qoder-kimi/run --tasks-only
```

审核进程按原顺序附加图像，检查 Qoder 会话所选的模型名称。模型不匹配时停止并记录错误。任务结束后可关闭窗口一。`--tasks-only` 保存在线采集结果，跳过全局补图、离线处理和地图冻结。每个请求目录的 `usage.json` 保留 CLI 报告的积分，缺失的 token 用量记为 `null`。

### Qwen + GPT 配置

```bash
bash scripts/setup_env.sh model
bash scripts/download_models.sh --label-27b
bash scripts/download_models.sh --label-9b
```

若已有完整 capture 和冻结 map，可以只生成一次实例和输入：

```bash
.sim/bin/python -m cognitive_vln.cli replay-objects \
  --map RUN/map/map.json --capture RUN/capture \
  --sam31-mode hybrid --output artifacts/frozen-sam31 --freeze-only
```

两路 SAM 缓存独立按原始模型与请求命中，已有文本/自动缓存不需要重复计算。
再分别生成两个地图，不重新推理 SAM：

```bash
for model in Qwen3.8-27B Qwen3.5-9B; do
  .sim/bin/python -m cognitive_vln.cli replay-objects \
    --map RUN/map/map.json --capture RUN/capture \
    --frozen-instances artifacts/frozen-sam31/frozen_instances.json \
    --label-model "$model" --output "artifacts/label-$model"
done
```

只比较语义时可直接调用 `label-instances --input .../frozen_instances.json
--model Qwen3.5-9B --output artifacts/labels-9b`，无需 Habitat/SAM GPU 推理。
详见 [独立标注接口](docs/instance_labeling.md)。

### 房间自主探索与受控消融

默认启用 `room_exploration` 的四项能力：自主地标发现、导航相关房间充分性、主动观察、在线感知。普通连续运动与沿途补看由安全执行器负责。GPT 可以延后标注不确定的物体，主动选择更清晰的观察点。获取证据后仍需要验证知识缺口和入口通行性。所有 unresolved、blocked、partial 均保留，最后一次全局覆盖独立执行。

运行状态位于输出目录的 `agent/knowledge_state.json`、`agent/knowledge_state_events.jsonl`、处理账本及冻结 manifest。旧产物的语义证据与真实采集证据不混用。在线区域/入口检查只生成测量候选，离线继续独立验证几何、两侧照片和实走跨越；局部未确认 scope 不能变成 verified。

生成四组匹配配置（保持同一基础配置的场景、任务、模型、预算等字段，分别使用独立输出目录）：

```bash
python scripts/prepare_v7_ablation.py --config configs/main.json --output configs/ablation_v7
for ARM in core45_offline gpt_landmarks gpt_room_sufficiency full_agent; do
  .sim/bin/python -m cognitive_vln.cli map --config "configs/ablation_v7/$ARM.json" --output "artifacts/ablation_v7/$ARM"
done
```

配置生成不等同于实验完成。地图质量、False-Sufficient Rate（独立标注）、GPU 故障注入以及小模型 SR/SPL/nDTW/sDTW 必须在同一真实场景和冻结评测协议下实测。

独立房间充分性标注格式为 JSON `{"room_id": true}`（每个房间一个布尔标签，评估员独立判断）。使用 `python scripts/evaluate_v7_room_sufficiency.py --rooms <冻结地图目录>/room-knowledge.json --labels <独立标注.json> --output <评估结果.json>` 计算 precision、recall、False-Sufficient Rate 及 blocked/partial；缺失标签不会按正确或零错误处理。
