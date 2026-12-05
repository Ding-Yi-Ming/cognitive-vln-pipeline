# Cognitive-VLN

当前唯一研究协议：R2R-CE 官方仿真设置、随机任务驱动的 GPT 语义局部建图、最后一次全局补漏、冻结后的统一证据地图导航（当前默认仅使用冻结地图；实验性现场增量感知可独立恢复）。旧实验入口和历史场景专用复核文件不再提供。

详细要求：[当前建图协议](docs/mapping.md)。唯一仓库默认配置：[configs/main.json](configs/main.json)。

## 环境和资源

仿真使用 Python 3.9、Habitat-Sim 0.3.3 headless EGL 和 NumPy 1.26.4。Qwen、YOLOE 和独立文本编码器使用 Python 3.12 模型环境、PyTorch 2.8.0 和 Transformers 5.3.0；Qwen/YOLOE 在 CUDA 上运行，文本编码器在 CPU 上运行。

```bash
scripts/setup_env.sh sim
scripts/setup_env.sh model
scripts/download_models.sh
```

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

在 shell 中配置 `MAP_LLM_MODEL`、`MAP_LLM_API_KEY`（可选 `MAP_LLM_BASE_URL`，参见 .env.example）。以下使用同一套官方配置，无需再指定版本或 teacher/review 模式。

```bash
SIM=.sim/bin/python
ROOT=artifacts/current
# 5 条随机任务 → 最终全图补漏 → 连通几何图 → 自动四维标注 → GPT 增量语义复核
$SIM -m cognitive_vln.cli map --output "$ROOT"
# 冻结后独立评测 20 条留出任务
$SIM -m cognitive_vln.cli evaluate --map "$ROOT/map/map.json" --output "$ROOT/eval/9B-map-only" \
  --weights models/Qwen3.5-9B --navigation-policy map_only
# 可选：仅在地图冻结后独立对照官方 NavMesh（结果不参与建图）
$SIM -m cognitive_vln.cli reference-audit --map "$ROOT/map/map.json" \
  --navmesh data/mp3d_example/scenes/mp3d/17DRP5sb8fy/17DRP5sb8fy.navmesh \
  --output "$ROOT/reference_audit.json"
```

新版建图默认同时采集前/左/后/右四向 RGB-D、四个 90° 仿真距离扇区（近似 MID-360 的 360°视场）和四向朝下的短距深度，用实际地面支撑、雷达命中、净空、落差和移动反馈统一计算通行性。只有建图额外使用这些传感器，评测仍沿用原前向相机；这是额外传感器的预建图协议，不是标准 RGB-D-only VLN。Habitat 使用仿真真值位姿，不声称运行了真实 SLAM 或模拟了 MID-360 的非重复扫描、IMU 和噪声。最终全图补漏优先运行程序选路，无法继续时才调用 GPT（默认最多 8 次额外请求；语言任务和最终语义复核另计）。复用已有 YOLOE 权重低频识别泳池/玻璃；检测无可用词表或深度时无法保证识别。地图只显示可通行、阻断、未知。楼梯/坡道使用 RGB-D 和距离端点的局部地面高度、连续支撑及净空检查，允许原生 0.25 m 前进（参考 Habitat 默认 0.20 m 跨步、45° 坡度限制），每步重新观测；只有真实运动确认跨层边。正式导航复用实走三维路径，保留实时碰撞与危险区域约束。连续实走楼梯/坡道的上下端强制生成配对决策锚点，双向路线存于 geometry.elevation_connectors，地图冻结和评测均检查两端及正反路径，小模型候选包含上升/下降方向和高度差。当前 v8 将与真实地面锚点相接、具有足够连通零深度像素的大块地面缺失区域，在单次观测中直接投影为不可通行区域（不仅是约 0.30 m 的边缘）；逐格反投影验证朝下、有效距离 5 m 内的实际零深度像素，不补齐未观测范围。小缺失仍使用 v7 短轮廓/多位置证据。真实地面、可跨越台阶及实走轨迹优先；全黑无锚点、黑色纹理、缺失墙面/天花板不自动封闭通路。全局补图优先尚未检查的高信息量边界，提供多个已验证的安全观测点；存在实测地面/障碍冲突且障碍另一侧有未连通候选地面时安排复查，而不是自动清除障碍。已经连通的普通高低起伏不再作为强制补图目标，真实楼梯探索保留。v8 capture 可离线重放；旧 v4 缺少向下原始深度，v5/v6/v7 在线覆盖摘要采用旧算法，正式建图请使用新输出目录采集，避免在线/离线审计不一致（mapping_evidence_protocol=range_visible_ground_regions_v8）。楼梯连接协议仍为 walked_elevation_connectors_v1。可用 `map --resume --output "$ROOT"` 继续新版既定任务序列或处理已采集数据的后续建图阶段，不新选任务、不覆盖已冻结地图。旧中间地图若缺少新版实例融合标记，使用同一采集数据在 `geometry_current` 中重建，不覆盖旧产物。若最终全局探索因无有效回波、不可安全接近的边界或动作预算受限而结束，但已确认导航图连通、真实访问点均已连接且通过几何验证，则允许导出覆盖不完整的地图（coverage_status=partial），未知格仍不可通行；真实几何/协议错误或 GPT 复核提出实际安全复查时仍不冻结。没有 YOLOE 权重时可加 `--no-detector`；评测可通过 `--weights` 指定小模型权重、`--modes full` 或 `--modes compact` 指定当前证据输入格式。官方参数、种子、探索预算等由同一配置管理。

建图的全部阶段（任务执行、局部补图、最终全局补图）都支持目标点级导航：GPT 输出 `navigate_to` 选择当前地图提供的 P 路点或 F 边界安全接近点，不必逐个输出转向和前进。程序沿已确认的连通单元图规划路径（候选点 Dijkstra、单目标 A*），每次真实位移后更新证据并重规划，沿途继续采集各传感器及必要的任务路线观测；新障碍、未知区域和预算仍受原有安全条件限制。到达或无法安全前进才重新决策；最终全局补图优先由程序自动选择并执行完整边界接近路线。路线不是任务完成条件，任务 STOP 仍由 GPT 判断。 每个 0.25m 前进动作前都融合当前位置的周围观测并检查缺口，必要时在原地自动补视角（无需额外 GPT 调用），到达下一位置也立即检查，包括任务终点；不再每隔 1.5m 才检查。排除不可见、遮挡和无回波造成的未知区域，不能把局部视野已检查等同于整个房间已完整建图。日志 `route_station_checks` 记录实际采集视角、有效深度与剩余未知方向；只在仍有可解决的本任务区域缺口时启动局部自由探索，最后一次全局补图仍独立执行。四向相机属于建图阶段的额外仿真传感器，实机单相机需要相应转动或额外摄像头；正式评测保持原前向传感器。新版本改变采集配置，需新建输出目录。决策日志记录目标坐标/层、实际动作数、重规划次数、到达状态和失败原因。默认最多提供 18 个普通路点，另列所有可安全接近的边界；不能使用未提供坐标或跨越未验证的高度层。


## 实机 MID-360 + RGB-D + SLAM

实机采用成熟的 [RTAB-Map ROS2](https://github.com/introlab/rtabmap_ros/tree/ros2)，而非在 Python 中自研 SLAM。已有 Livox MID-360 驱动输出 PointCloud2、RealSense 对齐 RGB-D、时间同步及标定 TF 后，按实际话题设置环境变量，运行 `scripts/rtabmap_mid360.sh`（可选已有 FAST-LIO2 里程计）。另开终端执行：

```bash
python -m cognitive_vln.v2.ros_slam --base-frame "$BASE_FRAME" \
  --radius "$ROBOT_RADIUS_WITH_MARGIN_M" --height "$ROBOT_HEIGHT_M" \
  --output artifacts/robot/traversability.json
```

程序消费 RTAB-Map 的优化后 `cloud_ground` 和 `cloud_obstacles`、同时间戳的 SLAM TF，重新计算当前楼层机器人中心通行地图并发布 `/cognitive_vln/traversability`（0/100/-1）。ROS 实机接口和仿真采集分别运行；实机不依赖 Habitat/NavMesh。实际雷达话题、TF、机身尺寸需实测配置，ROS2 运行及硬件数据验证仍需在机器人上进行。详见 [当前建图协议](docs/mapping.md#实机-rtab-map)。

## 9B 地图隔离实验（当前默认）


### 物体级语义建图（YOLOE-26s）

- 采集 GPT、最终 GPT 复核共享明确的语义标注契约：地图为后续很小的端侧模型服务，区域、几何连接、独立物体和区分属性各司其职；新进入/观察时从真实图像发现类别，不依赖当前任务目标；拒绝同一实例的重复标签，保持不同实例和适当的小物体。程序端类别过滤只作为防止冗余写入的保护。
- 离线物体检测默认 `models/yoloe-26s-seg.pt`，使用固定的 **212 类粗粒度室内物体 Text Prompt 词表**（详见 [跨数据集词表统计](docs/object_vocabulary.md)），不是原来 4,585 类的 PF 模式。默认 `mapping.detector_expand_observed_cues=false`，GPT 区域/导航 cues 不扩充词表，也不直接生成物体实例；GPT 仍负责房间/区域的语义划分、已有检测的确认/拒绝/不确定状态、导航角色及有证据的属性，不新增或改写 YOLOE 类别，也不附加具体用途子类。厨房/浴室橱柜统一 cabinet，信箱/吉他盒统一 box；别名只在检索时匹配大类。可使用 `mapping.detector_classes` 显式覆盖词表；只有显式开启 `detector_expand_observed_cues=true` 才恢复先前混合物体标注实验。**不读取评测指令或官方房间标签**。不保证全部物体检测正确或完整。
- 只将独立物体（包括小物体）投影、融合并绑定接近位置。场景、墙、地板、门、楼梯、玻璃隔断、铺设地毯/材质/颜色等不作为独立物体写入新地图；独立可辨认的 rug（含 doormat、bath mat 等语言别名）保留为物品；仍保留原始采集、区域属性、几何连接和危险区域处理。未确认物体仍标记不确定。新图记录权重 SHA256、Ultralytics 版本、实际词表与过滤审计；最终 GPT 的非物体补充也不能进入物体层。
- 采集时玻璃/水域使用单独的危险类别提示，沿用原传感器验证和安全阈值。复用已有 capture 时直接回放原有危险标注，不重新改变几何采集。extended 导航仍使用原 PF 权重，默认 map_only 不加载它。
- 现有 `ultralytics==8.4.28` 已支持 26s。先更新模型环境依赖、下载官方带校验的实例分割权重和 MobileCLIP2 文本编码器：

```bash
.model/bin/python -m pip install -r requirements-model.txt
bash scripts/download_models.sh --detector-only
# 用原有完整采集重建，不覆盖已有地图，不重新执行采集任务：
cognitive-vln rebuild-map --capture /path/to/old_run/capture --output /path/to/yoloe26_run
```

`rebuild-map` 复用 capture 内的原配置、RGB-D/雷达、实走路径和危险标注，仅从当前配置（或 `--config`）替换物体检测权重、词表和离线检测分辨率；仍需通过原几何验证及 GPT 最终复核。原冻结地图可继续做历史对照。当前物品层实验默认使用 replay-objects 的 SAM 3.1 + Core 37 类固定词库与 GPT 定向审核。仅显式选择 --detector-backend yoloe 且不传 --current-vocabulary 时，才复用冻结地图的原词表、校验原 YOLO 模型进行历史分辨率消融。区域分割算法和 9B 打分/STOP 策略保持不变。

离线物体检测默认使用 `mapping.detector_rgb_resolution=648` 与 `mapping.detector_imgsz=648`。仅在原采集位姿重新渲染真实高分辨率 RGB，保留原 224 RGB、256 深度、FOV、轨迹和危险检测；不把旧图插值冒充新细节。Ultralytics 可按模型 stride 自动调整实际推理尺寸。

只比较物体检测分辨率时，无需重新采集、运行 GPT 或修改区域划分。使用已有冻结地图的词表和模型校验：

```bash
cognitive-vln replay-objects --detector-backend yoloe --map /path/to/baseline/map.json --capture /path/to/original/capture --output /path/to/yoloe648
```

输出包含 `map.json`、`comparison.json`、逐帧 `detections.jsonl` 和高分辨率图像供人工核验。保留此前 GPT 确认实体，替换未复核检测，重新绑定物体相关证据，不代表新实体已通过 GPT 验证。必须具有原场景、navmesh、深度和采集清单。


### SAM 3.1 物品分割（当前实验默认）

当前实验使用 `replay-objects` 默认 SAM 3.1、Core 37 类、0.50 阈值、40 cm 同类实例合并与定向 GPT 复核；也可用 `--vocabulary-tier full` 对照完整词库。该路径不启动 YOLO。历史完整 `map/rebuild-map` 建图入口尚未迁移 SAM，不能用于 SAM-only 对照。独立安装环境、申请权重与运行命令见 [SAM 3.1 实验](docs/mapping.md#sam-31-物品层独立对照实验)。

### 稀疏高层地标与局部接近点

新冻结图记录 `source.landmark_hierarchy_protocol=region_landmark_local_approaches_v1`。固定词库的当前地图自动记录 `source.core_landmark_policy=core_vocabulary_reliable_landmarks_v1`：核心 37 类物品在可靠多视角定位或 GPT 确认后成为 `global_landmark`；有高风险标记的物品需先通过 GPT 复核，其他物品保留为 `local_object`。完整物品词库不删除，区域命名仍由 GPT 开放标注。历史混合标注地图保留原有角色逻辑。每个重要地标最多选一个代表性接近点；当前固定词库先独立确定区域代表点、拓扑关键点、门口/区域跨界节点、楼梯配对锚点与 1.25m 图距离覆盖补充点，再添加核心物品节点。物品重放保留原高层图已记录的非物品锚点（旧图没有节点来源时恢复可明确识别的非物品锚点，并按当前几何规则重建共享锚点）；只替换物品地标，不因物品改变而移动几何覆盖点。高层图通过 decision_graph.base_nodes 和 object_nodes 记录两类锚点，可以重叠。原始几何及物体接近点不删减。每个有接近点的局部物体关联一个已有的粗导航代理节点，这不是物体到达位置。

仅在新协议图的默认 map_only 评测中，非代表性物体接近点在当前机器人到该点的已验证最短路不超过 2.3m 时才进入候选及局部证据；可在 evidence.local_object_activation_m 调整。远处指令明确提到的物体只通过粗导航代理提示其所属区域，不作为到达证据。高层路径不附带远处局部物体事件。原始图及旧地图评测兼容，不重新启用 MiniLM、SCAN 或实时语义模块；9B 原始 logits、STOP 和底层安全条件保持不变。


`evaluate --navigation-policy map_only` 为默认策略。保留所有新版离线建图功能和地图数据，不改写冻结图；导航阶段恢复历史关键词目标检索、候选分组、五部分文本证据、近期执行历史及 Qwen 原始 logit argmax。关闭 MiniLM、SCAN、实时 YOLOE 语义叠加及新版视觉决策（仍使用实际 RGB-D 做底层安全避障）。当前三维路线执行和安全校验保留，因而这不是对历史运行时代码逐字节回退。不存在硬编码任务完成、STOP 掩码或参考路径辅助决策。

使用同一 9B 权重、两种证据形式、地图中的原始划分和相同评测配置分别对比历史 schema 3 和日志中的 schema 7 冻结地图。历史单层图没有现行楼梯锚点协议，只能明确加 `--allow-legacy-flat-map` 使用，且仍须满足 GPT 复核、参考无关、传感器连通和原始传感器配置约束。请使用原环境中可访问的 capture_root（含 split.json/config.json）。输出目录独立，protocol.json、summary.json、episode 日志记录 navigation_policy；不得混用历史结果。

```bash
# OLD_MAP、NEW_MAP 指向两次日志对应的原始冻结 map.json；不要重新建图。
$SIM -m cognitive_vln.cli evaluate --map "$OLD_MAP" --output artifacts/isolation_old_9B \
  --weights models/Qwen3.5-9B --navigation-policy map_only --allow-legacy-flat-map --modes full compact
$SIM -m cognitive_vln.cli evaluate --map "$NEW_MAP" --output artifacts/isolation_new_9B \
  --weights models/Qwen3.5-9B --navigation-policy map_only --allow-legacy-flat-map --modes full compact
```

将 `--navigation-policy extended` 指定到合规的当前 schema 7 地图，即可恢复原先的 MiniLM、SCAN、实时增量感知和视觉决策。下一步先比较两张冻结地图，再逐项改区域/地标/高层图，不将新模块重新引入本轮因果比较。

### 区域名称与区分属性分离

新图记录 `source.region_naming_protocol=atomic_region_names_v1`。区域名称始终等于简短的开放词表功能类别（例如 kitchen、bedroom、living room，也允许新的常规功能类别）；不能拼接颜色、大小、家具或位置描述，不能用 mixed functional area 等笼统类别代替实际分区。功能无法确认时名称只为 room/area/space，已观察的 1–3 个区分特征单独存入 features。同名独立区域通过 region ID 区分。默认 map_only 只为当前、候选、局部拓扑、近期历史和相关连接涉及的区域提供独立特征索引：未知功能或同名区域保留区分特征，普通单一功能区按指令相关性提供特征，不将其作为物体节点。旧冻结地图不改写；生成或重新细分的新图采用新协议。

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


冻结地图使用 schema 7：全局 GPT 语义区域划分与可选区域层级、自适应跨视角实例融合、原子化语义（短房间类别、可见特征、物体类别及按需属性）、运行时动态组合路径证据。取消独立 GPT 自由文本语义记忆；已有 schema 5/6 冻结图需重新复核生成新版地图。在可选的 extended 策略下，任务相关实时感知启用，按位移/视角低频运行 YOLOE，持续检测完整指令检索出的所有相关物体，不因已有同类实例停止。使用实际 RGB-D 三维支持与冻结地图、任务内已发现实例去重；不同位置的新实例保留独立 ID，优先关联已有可达接近点，否则仅在已验证可通行地面且可安全连入现有图时新增临时接近节点与双向边。冻结地图不变。YOLOE PF 词表有限；需要指定开放文本目标时，可配置已部署的 `live_semantics.text_prompt_weights`。详见上述协议。

在 extended 策略下，运行时 **Qwen 只进行多模态候选字母 raw-logit argmax（含 STOP），不再生成指令解析、任务进度或任何文本**。独立的 CPU 文本编码器 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)（约 22.7M 参数、384 维）预编码冻结地图中的类别、别名、属性、已验证接近位置，以及 YOLOE-PF 实际词表。每条原始指令仅初始化一次短语向量检索，使用余弦相似度和完整名称匹配，按位置、候选路线及历史选择有限地图证据；最后匹配到的地标只作为原有候选检索的软目的地提示，不是解析得到的真实终点，更不是 STOP 条件。编码器同时匹配 YOLOE 现场检测标签，结合真实 RGB-D 与既有或经验证新增的可达接近点保留单次未确认观测；语义相似不是实例身份或属性证据。地图和词表都不含目标时仍保留完整指令和视觉，不保证触发补检；无匹配时不强行构造查询。脚本会下载固定版本的 MiniLM 权重，不需要额外安装 sentence-transformers。模型缺失时明确报错，不会回退到 Qwen 文本生成。

extended 策略按真实执行记录维护近期历史和有界采样的早期历史。每轮小模型仅调用一次，仅观察当前 RGB，不检索、不拼接、不输入历史建图图像（历史建图观测仍可供离线建图与复核使用）。候选分组和 STOP 政策不变；运动和转向中的真实观测均可触发间隔检测，只有新增可达语义实例/接近点才提前结束宏动作以重新决策。默认相邻检测位移间隔约 0.75m 或视角变化约 30°，不逐帧调用。日志分别记录 Qwen 打分（零生成 token）、文本检索命中及 encoder 的调用、token、耗时，并保存编码器权重哈希、索引初始化、实例去重、临时节点与连接边的日志。此改动不改变地图 schema 7，无需重建已经合规的地图；评测请使用新输出目录。

离线测试：`python -m pip install -e '.[test]'` 后执行 `python -m pytest -q`。本项目不将实际数据、模型、运行产物或凭据提交到 Git。

