> 当前主流程为任务整合 GPT Mapping Agent，正式执行方式见 [README](../README.md) 与 [实施记录](unified_map_agent.md)。本页其余内容保留几何、安全和历史技术说明；若与任务整合协议冲突，以新协议为准。逐任务结束后的局部补图不再是可运行阶段。

> 当前默认已切换为 [SAM 3.1 无类别分割 + 独立 VLM 标注](instance_labeling.md)。下文涉及固定类别提示词、SAM 类别投票及其类别审核的描述适用于旧版对照 `--sam31-mode text`。

# 当前建图协议：R2R-CE 官方设置、任务内联合导航与建图、最终全图补漏

仓库仅保留 `configs/main.json` 和 `cognitive_vln.cli` 的当前协议入口。旧地图不能当作新协议地图。

## 1. 官方设置与研究设置

场景来源统一为 Matterport3D / Habitat 官方资源。使用 `scripts/prepare_official_mp3d.py` 获取公开官方示例或导入通过官方授权下载的完整 MP3D Habitat 包；任务数据由 VLN-CE 官方发布。保留匹配的原始场景、NavMesh 和配置，不从其他导航论文资源包获取，不将诊断性纹理转换或几何修复版本混入正式评测。详见 README 的官方场景资源准备。

采用 [VLN-CE R2R 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml) 与 [Habitat-Lab v0.1.7 默认配置](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/config/default.py)：半径 0.10 m、高度 1.50 m、前向相机高度 1.25 m、RGB 224×224、深度 256×256、HFOV 90°、深度 0–10 m、0.25 m 前进、15° 左/右转、允许滑动、500 动作、3 m 成功距离。内部几何直接保留米制深度（不使用训练包装器的归一化数组）。停在 3 m 内且执行 STOP 才是成功；0.75 m 仅额外诊断。仿真器内部使用官方 `.navmesh` 执行碰撞/移动并记录场景及网格 SHA256（实验环境身份），但建图 Agent、任务选择、几何生成和全局审查均不能读取/查询它的通行区域、island、最短路径或点的位置。真实机器人不需要该文件。

RxR-CE [英文任务配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/rxr_vlnce_task.yaml) 使用不同机器人尺寸、相机和转动/俯仰动作；原始离散 R2R 也不是这套连续动作设置。此分支不声称支持 RxR。当前实验是同场景训练集内、划分不同轨迹组的 20 个留出任务，非完整官方 challenge/leaderboard 评测。建图任务预算、0.10 m 地图栅格、节点间距和 GPT 策略均是研究设计，不是官方参数。

建图与评测保留官方前向 RGB-D；建图默认另外使用四个 90° 距离扇区（<code>mapping.range_sensor</code>）和向下深度，评测不启用额外传感器。距离扇区为 Habitat 实际渲染的度量观测，近似 MID-360 视场，不模拟真实扫描模式、反射或 IMU。Habitat 位姿为仿真真值而不是 SLAM 估计。正常导航任务期间的真实转向环顾计入官方 500 动作预算；最后独立补图阶段另有明确上限。`capture_panoramic=true` 是显式额外传感器采集消融，不能称为完全官方传感器协议；它不改变评测传感器。不同传感器设置的评价不可直接混比。

## 2. 固定随机任务：前几次扫干净局部，最后一次补齐全图

- 保持随机种子 173 和原始随机抽样：5 条不同轨迹组的建图任务、20 条独立留出评测任务。建图前冻结 `split.json`，任务 ID、顺序均不得根据地图或指令调整；本协议执行完整预采样序列，第 5 条（或配置的最后一条）固定负责全图补漏。不能读取目标位置、参考路线或官方可通行地图。
- 前 N−1 条任务阶段优先完成指令，并充分观察沿途房间、走廊、侧面、身后与门口。只补当前经过区域中的未知/不确定空间，避免额外重复扫描已见区域。若局部有难以解释的空白、遮挡或模糊边界，主动找真实安全视角确认；如果已识别开放门或通道、能够观察到另一片空间，则记录门、可见内容及边界，把深入其他区域的探索推迟到最后，不把开放边界假装成墙。
- 每个任务结束时记录真实终点 `task_end_step`。任务内可插入有预算的观察，STOP 后不再启动局部探索。非最终任务直接衔接下一任务。
- 全程保留官方前向 RGB-D、15° 转向和 0.25 m 前进。自动检查每次移动前后的视野缺口，沿途按传感器收益和预算补看，复用已取得的有效视角。GPT 可以针对尚未解决的问题另选观察位置或方向。
- 全部任务结束后从实际终点开展一次全局补图。GPT 结合实测图像、已走轨迹、先前观察位置、预估新增证据和历史失败选择下一目标。只有几何检查通过时才开放 `COMPLETE_GLOBAL_COVERAGE`。没有安全进展时用 `BLOCKED` 说明原因，保留未知区域。接口错误保存现场。
- **建图循环保护（TASK 与全图阶段）**：除同一 frontier 无证据暂停和单次已知路径循环中断之外，跨决策比较实际 XYZ、绝对动作方向和真实目标坐标（不依赖 F/P 临时标签）。默认最近 12 决策内同位置同动作 3 次、三次返回同一位置（例如 A→B→A→B→A），或 5 决策原地无有效运动，同时新增几何证据不足 6 个格状态，则触发 `mapping_loop_recovery`；单次路径内部 `route_stalled` 也立即触发。首次全图循环由 GPT 结合近期轨迹/地图/真实图像选择不同安全动作；再次重复失败动作或复核后循环仍持续，控制器结束该阶段（任务 `loop_blocked`，全图 `global_blocked`），保留未知边界，不制造成功 STOP 或完整地图。有效新证据或连续离开旧循环区域的实际运动可恢复正常探索。全图复核仍受 GPT 与动作预算约束；普通沿已知路径移动以及真正获取新证据的重复访问不触发停机。每条轨迹保存 `mapping_loop_events`、恢复请求和中止原因。
- 预算：官方每条导航任务仍最多 500 动作；前期局部补采共享该任务剩余额度。最后全图补漏拥有独立可配置的 500 真实动作上限（`mapping.post_task_exploration.final_global_max_actions`，不是官方任务动作上限，也不是最少探索动作数）。任务的动作/距离/成功率只统计到 `task_end_step`，地图融合所有实际观测。全图已足够充分时允许额外动作 0，只进行最终检查。所有任务间的重置不构造虚假连接。
- 记录 `route_surveys`、真实帧与转向索引、`post_task.scope`（local_region/global_completion）、终止原因和额外动作数、`deferred_frontiers`（坐标和真实证据引用）。`coverage_progress.json` 分别统计局部和最终全图补采，不设最低决策次数或固定新增格数门槛。
- `mapping/coverage.py`：`sensor_connected` 默认。仅使用记录的 RGB-D、距离点云、自身位姿及实际移动反馈，构建首个建图起点的已知连通域。观察到自由但没有确认连接的区域保留为待确认证据，不生成有效导航节点、不伪装成墙；不使用官方 island。实际走过的中心格与相邻运动记录保护狭窄路径不被过度净空筛除；尚未走过的区域仍须通过传感器自由空间与机器人净空检查。高、低层图均需连通，高层边须展开为连续底层路径。
- **可导出性与覆盖完整性分离。** `ready` 只表示满足最终可用地图门槛：固定随机任务已执行、最后全图阶段有记录并正常结束（包括明确阻塞或动作/决策预算耗尽），首起点有效图连通、所有真实访问点均已连接、已观测自由空间超出实走轨迹、至少一条 GPT 主动 STOP 的任务，并且在线/离线观测摘要匹配。几何边和实际跨层楼梯连接仍逐一验证。未解决的 frontier 不再单独阻止导出，`coverage_status=partial`、`unresolved_coverage_reasons` 和 `global_pass_accepted=false` 明确记录覆盖受限；只有严格全图检查通过才为 `observed_frontiers_resolved`，两种状态均不宣称真实覆盖率。API/运行错误、未执行最后全图检查、断开的真实已访问点或无有效几何证据仍阻止冻结。
- **可见地面缺失区域（v8）。** 标定后的米制 RGB-D 和向下深度中，连通的大块零深度区域在与实际测得的多个地面格相接时，直接将朝下、有效范围 5 m 内的整个可见地面投影标为不可通行，不再只标轮廓约 0.30 m。逐格反投影验证实际零深度像素，并检查最近有效深度端点是局部地面，避免跨遮挡物补区域。小缺失仍走短轮廓或多位置（相距至少 0.15 m）证据规则。真实地面、实走路径、有效台阶支撑优先；有深度的黑色纹理不算边界，墙面、天空或天花板缺失不等于地面中断，无真实地面锚点、未观测范围保持未知。区域与轮廓统一写入 support_boundary/blocked、净空、运动检查和探索 frontier；不是凭空补墙。原始向下深度/标定格式不变，使用新的 v8 采集目录避免在线/离线摘要冲突；冻结后才使用官方 NavMesh 独立审计，不参与融合。
- **有限补图仍是最后保护。** 已采集方向不重复扫描；对于缺乏足够几何证据、仍未闭合的 frontier，保留前版局部证据摘要和默认 3 次无收益暂停机制，邻近证据变化时重启。暂停不改变几何占用。此机制不代替上述地面边界判定。
- `semantic/annotation.py` 与 `mapping/semantic.py` 自动完成四维节点属性：几何（位置/栅格/净空）、拓扑（度数、出口方向、割点、端点、交叉口）、语义（区域、地标、证据/置信度）、导航（可达、目标接近点、门口、决策锚点）。在连通栅格上以净空盆地为标记，按最大瓶颈净空/图距离进行分水岭式区域划分，以已验证的几何边计算区域相邻关系；不将几何盆地等同于真实房间。废除固定重要性评分，保留割点、端点、门口、实际目标接近节点和区域连接节点，按图距离补齐决策节点；所有高层边展开为原低层几何路径。
- `mapping/build.py`：仅对不同视角/位姿的已采集画面运行 SAM 3.1，先按三维支持范围和尺度自适应距离关联；跨类别须有强双向重叠和充分深度支持，类别由独立视角证据投票，融合中心取中位数；再合并 XYZ 距离不超过 40 cm 的同类实例；默认使用固定 Core 45 类室内物体词表（见 [词表统计](object_vocabulary.md)），不从 GPT cues 扩展或生成物体实例；仅显式开启混合提示模式才保留历史 GPT 视觉补充。排除场景、结构和区域属性类检测，保留独立物体的单视图和无可靠深度观测。深度缺失时为可见线索而非坐标目标。`semantic/review.py`：提交实际整图、每个已观察区域代表帧、实例按深度支持/检测置信度/掩码面积筛出的代表帧、新颖/不确定地标的图像及检测框、先前暂缓入口证据；默认最多 72 张代表视图，区域/入口覆盖优先于软上限。GPT 返回房间命名、视觉关系、物理复查请求等增量；默认固定检测模式只确认/拒绝/标记不确定、添加有证据属性与导航角色，不新增或重命名物体实例。混合模式保留原语义纠错/补充能力；无权改写栅格或生成边。真实物理复查请求仍拒绝冻结；所有具有视觉证据的区域必须复核，已知用途使用常规简短类别；用途不确定必须给出 1–3 个真实可见室内特征。没有可绑定内部视图的几何盆地保留实测面积表示和 geometry_only 状态，并在审核统计中列出；不能把几何盆地当作已识别的真实房间或编造室内特征。未知物体保持不确定，不承诺物体全标。最终地图 schema 7（旧冻结地图需重做语义复核）。实际请求的选图数、总观测数、图片数和有代表证据的实例数写入 `semantic_observation_audit`，GPT API usage 仍由 `teacher_calls.jsonl` 记录。
- `semantic/semantic_atoms.py`：原子化语义。房间存储 `category` 和 `features`，程序生成 `label`。如已知用途 `theater room`，直接使用类别作为名称；用途不明 `category: room`、`features: [sofa, television]`，生成 `room with sofa and television`（状态 uncertain）。不得在名称/特征里写左右、前后、门后或相邻区域关系，不允许 unknown 或长自由描述代替特征。物体类别、实例、可选少量属性独立存储，位置与归属由程序计算。独立 GPT 语义记忆模块取消。
- `semantic/map.py` 与 `semantic/retrieval.py`：保留有向路径空间事件和实体索引，按真实候选路径、机器人朝向、区域变化、沿途有证据的地标以及当前指令组合导航证据。已知房间默认只给类别；语义特征与物体属性只在指令相关时补充，或作为未知用途区域的精简名称。属性不独立作为物体接近点；路径改变或平滑后重新计算方向、相对距离与顺序。不将隔墙的欧氏近邻当成路过地标，不改写地图几何和连通关系，不预写面向特定任务的路线文案。
- **可选 extended 策略中的导航任务相关持续感知**：对完整指令向量检索得到的全部物体类别（包括沿途地标；不限于提示终点，不受小模型输入上限约束）进行同一轮 SAM 3.1 检测。每移动约 0.75m、视角改变约 30°，或新的实际观察方向才运行一次；每次决策、真实移动和转向都检查触发条件，不因地图已有匹配物体停止。实际检测标签经 MiniLM 匹配，深度局部化与水平距离不超过 2.5m 后，按类别/别名及三维中心、三维支持范围与原图及本任务新实例关联，同一图内不同实例不合并。已有关联实例且有接近点时只记录观测，不重建；新实例优先复用已有连通且当前未观测占用的接近节点；缺少离散节点时仅在已验证可通行地面上生成临时接近点，并通过实际传感器验证的地面连通性和当前占用检查连接至图，不能把桌面目标本身或未知地面变成导航点。缺少真实深度或安全连通证据时不创建节点，记录未能绑定的观察。新实例依然未确认，语义相似不证明固有属性或实例身份。仅新增可达目标才提前返回高层决策，保留已有 STOP、候选分组逻辑；SCAN 仍可用于缺失检索提示。SAM 一次接收所有相关的已核对提示词。日志记录原始检测、相似度、去重、未绑定观测和临时图节点及边；叠加只对本任务有效，不修改冻结地图或其他任务。地图和词表都缺失时不保证检索到该目标。
- `mapping/reference_audit.py`：独立的**冻结后**评价入口，才允许使用官方 NavMesh，输出真实覆盖率、误通行率、漏建面积、IoU 等；只读冻结地图并报告 SHA256，不生成、修改任何导航图，也不把 GT 指标、缺失坐标或岛屿位置反馈给任务选择或建图策略。旧参考辅助模式 `observed_verified`、`oracle_reference` 禁止进入建图或 导航评测流程。
- 当前配置默认不提供临时方向局部候选，优先已有重要拓扑/地标与底层已验证几何节点；若没有高层候选则纳入附近低层节点。实际开始位姿需要通过有效路径接入图，接不入则报告 `start_unattached`，不保留孤立临时节点。允许局部候选的研究消融也不得离开验证域。


### 研究借鉴与实现边界

- [Hydra (RSS 2022)](https://roboticsconference.org/2022/program/papers/050/) 的 places/scene graph 与 [VoroNav (ICML 2024)](https://proceedings.mlr.press/v235/wu24u.html) 的拓扑路径证据：本项目从 RGB-D 与执行轨迹自动构图、验证连接，通过图路径检索；没有复现原论文的 GVD/RVG 算法。
- [HOV-SG (RSS 2024)](https://hovsg.github.io/) 的区域分水岭、层次关联与 [SuperNav-1.5 (2026 预印本)](https://arxiv.org/abs/2611.29912) 的区域地图及 Agent 维护的场景记忆：采用净空标记的连通分水岭式划分，GPT 仅负责原子化房间类别、必要视觉特征与物体纠错，不采用独立自由文本记忆节点；不是声称自动划分等于真实房间边界。没有修改官方仿真通行区域。
- [ConceptGraphs (ICRA 2024)](https://concept-graphs.github.io/) 的 RGB-D 跨视角实例融合，以及 [IESM-VLN (EAAI 2026)](https://rcilab.khu.ac.kr/iesm_vln/) 的实例代表观测和属性：保留 SAM 3.1、以几何支持范围关联实例，不额外运行 CLIP 或 LLaMA Vision；选择代表性真实图片交给 GPT 添加必要语义。
- [CogNav (ICCV 2025)](https://yhancao.github.io/CogNav/) 的视觉实例与语义关系校正：GPT 只审核语义和提出有证据的复采请求；程序控制几何连接、位置和通行性。不能保证物体全标，也不能证明真实全图覆盖百分比。

### 多高度层与统一通行边界（range_visible_ground_contours_v7）

- 融合以真实足点高度做地面/障碍分离，地面高度由 RGB-D 和实际走过的中心点确定。采用固定 0.48 m 世界坐标高度层，仅作计算切片，不等同建筑楼层；不同高度相同 XZ 不合并。局部无实际通行证据的相邻高度差超过 0.20 m 时不能直接连边。
- 跨层连接只来自连续成功执行的 move_forward，碰撞、任务 reset、长距离位姿跳变均不产生跨层边。首起点连通域可以横跨多个高度层；未连接的走过位置仍阻止冻结。保存每格实测/近邻支持高度、跨层端点和逐层审计。最终语义复核按层显示地图，而不是叠平或只显示第一层。
- 边界 ID 由高度层和边界格重叠持续关联，frontier_history.json 记录实际尝试帧、位姿、方向、结果。历史仅帮助选择新视角，碰撞/失败不等于墙。小于通行宽度的封闭未知孔洞单独统计，未知仍不标成已观测自由或占用。外部开口仍须按证据处理。
- 程序根据实测连通栅格和实走跨层连接计算安全路线。GPT 可选 `coverage_candidates` 的目标，也可用 `navigation.map_point` 在完整地图图像上点选可达地面。坐标按图像宽高归一化，原点在左上角。只接受当前图层的精确落点，禁止跨墙、瞬移及穿过未验证空间。
- 旧单层采集协议的覆盖摘要与新版不兼容，必须在新输出目录重新采集；不要把旧 checkpoint 当作新版继续。冻结后参考评价按相同高度切片独立采样官方 NavMesh（含未观测高度层）；该近似统计不进入建图或动作选择。多层地图的实际探索与学生跨层执行仍需在真实场景重新验证。


### 统一通行边界

- `Fusion.observe_points` 接收注册到统一米制世界坐标的真实传感器端点。雷达/相机共用足点高度、机器人高度和净空规则；没有地面观测或实际运动支持的射线不自动成为可通行地面。有限的邻近支持只允许在射线可见的 0.20 m 范围内补采样空隙。低于当前足点 0.20 m 的已测返回阻止穿越（真实同层支撑可否定冲突观测），普通雷达障碍和失败动作目标不能被后方的相机射线清除。实际已走的中心证据优先。未见地面不等于墙。
- 仿真距离端点逐帧保存为 `range_*.npz`，记录来源、相机原点及实际位姿；采集、恢复和离线构图同一融合。实时安全选项以该融合地图为准，不再把旧射线投影当作可走地图。碰撞目标格持久化，不故意撞击探测，不把失败的整个房间标成障碍。
- `blocked` 是导航统一禁止掩码，`traversable` 为与起点连通且经过净空/高度检查的地图中心节点所在格，其他位置不确认可走。可视化只用绿、深灰、灰三种底色。内部仍保存已有的证据字段供审计和回放，不要求模型对不同边界分类。
- 采集阶段移除实时 SAM 3.1 危险检测，不影响离线物品分割。地面中断优先使用实际 RGB-D、距离回波和支撑边界机制；大块近黑区域必须与实际零深度形成足够大的连通像素组件。GPT 仍可对实际当前/补采仿真图像中明显真实水面或落地玻璃作辅助标注；水域需测量或锚定缺失深度，玻璃需两侧兼容实体边框及透射或缺失深度证据。疑似障碍禁止直接通行但不删除真实未知；有效地面和实走证据优先。历史 SAM 标注仍可重放，独立危险检测 benchmark 保留。透明或反射表面仍可能漏检，尚需实际验证。
- v7 将地面/零深度界面上相邻一致的投影射线栅格化为短连续边界段，填补采样间隙；不连接不相邻的无回波像素，不跨越实测支撑、障碍遮挡或未知门口。无明确地面锚点仍需分离的传感器视角共同验证。
- 全局边界提供多个已连通且分离的观察位姿，优先尚未检查的边界并结合预计新增证据与路径代价，针对选定方向补看一次再重新排序。实测地面与障碍冲突、且其另一侧存在未连通候选通行面时只创建复查目标；绝不因复查请求或尝试次数打开/封闭通道。没有新增几何证据的同一目标会暂停；新局部证据可重新激活。已连通地面的未行走铺路石不再强制探索，真正可拓展高度连通性的踏面仍可探索。
- 工具、观测证据和预算约定见 [在线决策说明](unified_map_agent.md)。全局补图和任务内观察都由 GPT 选择目的地。程序按已经确认的目的地连续执行，回传到达、失败、主动暂停和实测收益。

### 官方动作与楼梯通行

- 官方 R2R-CE 配置保持不变：半径 0.10 m、高度 1.50 m、前进 0.25 m、转向 15°、允许滑动、500 动作预算；加载官方预生成 NavMesh 仅用于 Habitat 本身的运动约束。建图及选点不查询 NavMesh。
- 对于不符合固定足点平面的局部地形，从注册后的 XYZ 返回恢复局部水平支撑、相邻高度变化与扫掠宽度，参考 Habitat-Sim 网格生成默认值（最大台阶 0.20 m、坡度 45°）。只有完整支撑且没有实测身体障碍、显式危险区域或失败运动位置时，才提供单步高度变化候选。缺失地面、大落差及高墙不通过该例外。上、下楼均使用原有 MOVE_FORWARD，预测高度仅用于安全判断，不设置机器人坐标。
- 成功动作记录实际 XYZ 和实走中心相邻关系；不靠观察到的上层地面或跨层 reset 建边。冻结图额外记录 walked_centers/walked_links，用于复用实走楼梯。小模型选择已有路线，控制器根据三维路径跟踪，每步检查实时障碍与碰撞反馈。局部确认的未踏过高差候选也进入 GPT 的决策输入，最终全局补图程序可直接选单步探索。
- 每段连续实走的明显高度变化（轨迹净高差 ≥0.30 m）生成两个实际坐标锚点：lower_elevation_anchor / upper_elevation_anchor。逐层保留中间几何节点，并把整段已执行、连通的栅格序列转换为上下两个方向的边；长平台可分成多段，平台上的其他边负责衔接。两端均是必须保留的决策节点，即使存在替代环路也不能被稀疏化删掉。冻结地图的 geometry.elevation_connectors 存放配对节点 ID、正/反向边链、高差及实际 episode/step 证据。冻结与评测会验证双向可达、边链连续且高差一致，缺失任一方向拒绝使用。
- 小模型的候选生成按实际连通路径提供上下端目标（包括临近端点的一步移动），至少优先检索每种可达的高度变化方向。紧凑及完整输入都保留候选 elevation.direction、height_change_m、已执行的升降历史、节点角色和所在高度。上下楼和水平左/右/直行分别表示；小模型仍自己选择候选字母及 STOP，程序只做几何选项和路径执行。已验证高度路径保留三维点列，避免二维平滑跨层捷径。
- 地图协议 elevation_connector_protocol=walked_elevation_connectors_v1；已有 range_visible_ground_contours_v7 采集可重新构建几何和 GPT 复核，不必重新采集已真实走过的楼梯；旧 v4 缺失向下原始深度，v5/v6 采集虽然有原始深度但覆盖摘要采用旧边界算法，正式运行请使用新采集避免审计不一致；没有实走证据的楼梯仍须探索，不能根据上层/下层 XZ 重合补边。
- **多楼层主动探测与完成审计（建图，不读官方 NavMesh）**：从累计 RGB-D/度量距离 XYZ 返回，在全部首起点连通栅格上搜索具备完整足宽支撑的升降动作；单个未连接台阶需要检查，至少两个同向连续台阶且累计高差 ≥0.25 m 才作为可能存在其他楼层的证据。候选 `elevation_passage` 带真实接近点、方向、坐标及持久历史；全图优先规划到已知安全接近点，每次只执行实时安全检查通过的原生一步。未走通或未被正向阻挡证据排除的入口不能因为离开视野、重复扫描失败或预算耗尽而消失。已有实走楼梯的横向重复候选仅在同高、连续有支撑且无障碍时合并为已处理。
- `coverage_progress.json`、`capture.json`、`exploration_audit.json` 和最终 `map.json` 保存多层审计 `multilevel`：0.48 m 底层切片与建筑楼层估计分别记录；大于等于 1 m²、具有实际到访及充分水平宽度的连通平台按至少 1.5 m 高差估计不同楼层，普通台阶和狭窄梯级不计作楼层。每个楼层及高度切片分别统计普通探索边界、升降入口和未连通已访问点；所有已发现入口和可探索边界处理完、固定任务及最终全图检查通过，才允许 `multilevel_exploration_complete=true`。仍有入口/一层缺口即为 partial 或 not_ready，不能把“没发现二楼”解释为“肯定只有一楼”。历史采集没有这项审计时新构建只能报告覆盖受限，不能追认多层探索完整。不可见或完全遮挡楼层无法凭空证明存在或不存在；楼层估计阈值不等于官方建筑标注。
- 默认台阶/坡度是仿真几何参考，不代表所有预生成 NavMesh 参数或 AS2-W 的实机攀爬能力。传感器遮挡可能需额外观测；不保证每个真实楼梯都可通行。

### 实机 RTAB-Map

`scripts/rtabmap_mid360.sh` 使用 RTAB-Map ROS2 官方入口，将 Livox PointCloud2（若驱动使用 CustomMsg 则需配置 PointCloud2 输出）、RealSense 注册 RGB-D 和校准 TF 接入 `Grid/Sensor=2` 的融合 SLAM。默认 RTAB-Map 自带视觉里程计；已有 FAST-LIO2 时设置 `ODOM_TOPIC` 使用其里程计（须正确转换到基座、同步时间、TF 无冲突），不在本仓库重实现或安装 FAST-LIO2。需先启动驱动并测量机器人实际尺寸。环境变量 `BASE_FRAME`、`RGB_TOPIC`、`DEPTH_TOPIC`、`CAMERA_INFO_TOPIC`、`ROBOT_HEIGHT_M` 必填，`LIDAR_TOPIC` 默认 /livox/lidar。

`python -m cognitive_vln.mapping.ros_slam` 订阅同时间戳的 RTAB-Map 优化全局 ground/obstacle 点云和 map→base TF。每次回环后的点云快照完全替换旧图，按当前足点选层，计算实际地面与机器人净空，输出 0/100/-1 的 ROS OccupancyGrid 和 JSON；不依赖 GPT。这里输出的是机器人中心允许通行的研究地图，不能再让 Nav2 重复膨胀同一个中心掩码；实际控制使用 Nav2 原始障碍物层、机器人 footprint 和实时传感器安全检查。接口目前不负责实机运动控制、多楼层合图或语义图的全链路采集，ROS2/实机实测待部署验证。仿真新协议使用自己的度量距离观测，并不能代替真实 SLAM 定位测试。

上游： [RTAB-Map ROS2](https://github.com/introlab/rtabmap_ros/tree/ros2)、[FAST-LIO2 MID360 配置](https://github.com/hku-mars/FAST_LIO/blob/main/config/mid360.yaml)、[Nav2 Costmap](https://docs.nav2.org/configuration/packages/configuring-costmaps.html)。

## 3. 运行

统一使用 README 中的 `cognitive_vln.cli map`，默认配置 `configs/main.json`、默认真实 GPT 建图及全图 GPT 复核。它依次执行采集、几何构建和证据审查，没有旧版交互、mock、历史场景复核入口。可用 `--resume` 继续未完成的随机任务或后续阶段，不能重排任务，也不能增加留出评测任务。若 GPT 最终复核仍提出补采请求，目前拒绝冻结，不自动重新开启已经结束的全图探索阶段。可在新实验里提高全局探索预算，并保持随机协议。

## 4. 冻结后独立评价（可选）

使用 README 中的 `cognitive_vln.cli reference-audit`，仅在最终地图冻结后执行。实验不可根据参考评价提供的缺失位置反过来补采同一次地图。参考图仅用于报告真实覆盖率、错误通行、漏建等指标。

## 5. 真实场景旧图审计（17DRP5sb8fy，仅历史事后结果）

以历史地图同一 0.10 m 栅格和层高，用官方 NavMesh Detour 离线采样：官方主区域 5258 格，独立岛 121 格；旧有效可走 4224 格（4031 格主域有效，193 格主域外，其中 79 格属于次岛，114 格不在官方 NavMesh）。遗失的 1227 格中 480 格已有自由空间证据、747 格未观察；旧观测中有 480 格原本被净空筛除但官方允许通行；历史对照可识别这一问题，但当前 sensor_connected 不能依据官方结果恢复它们，只能依据实际通行轨迹和新增传感器证据逐步确认。旧自由观测和官方主域的交集为 4511/5258 = 85.79%，不是自主建图时可用的信息。

之前用官方 NavMesh 得到的几何上限图只属于历史参考诊断，不是自主建图结果；本协议已删除生成参考辅助图的入口。新的 Habitat/RGB-D/GPT 实验仍需依赖实际场景 GLB、仿真运行时和 API 配置完成；多楼层的实际连通性仍需新场景运行验证。

## 6. 结构化任务检索与视觉决策

- 当前默认 `map_only`：冻结地图保持不变，使用历史关键词目标检索及五部分纯文本证据、原版候选分组与执行历史，Qwen 原始 logit argmax 选择动作。不加载 MiniLM、现场 SAM 3.1，不提供 SCAN，不输入当前/历史图片；底层仍用传感器进行安全避障，保留当前三维路线安全检查。以下三条扩展机制仅在 `--navigation-policy extended` 时启用。
- 独立 CPU MiniLM（all-MiniLM-L6-v2，384 维）先批量编码原子地图事实与当前 SAM 固定物体词表，每个任务对原始指令的连续短语做一次余弦检索（完整短语的字面匹配优先），缓存结果。只使用地图/检测词表中确实存在的标签、属性或接近点关系，不使用生成式解析，不预测任务进度。程序按当前位置和候选路线选择有限证据；最后命中的地标仅是软目的地提示（复杂顺序、否定或最后描述的参考物可能造成检索误差），不代表模型已经完成指令理解。无相关结果时使用空检索，仍保留原指令、真实视觉和历史；编码器调用失败明确记录 embedding_error。Qwen 每轮仅进行候选打分，不生成文本。历史保留近期实际执行记录与有界采样的较早执行记录（以时间顺序排列），不从候选计划推断任务完成。
- 结构化检索返回同类别的不同实例、属性/区域匹配与仅类别匹配、接近点、世界 XZ 距离和参考物位置。精细接近点保留多方向位置；GPT 可提供同帧可见地板的 foot_of_bed/front/threshold 等像素证据，程序验证深度、地面及连通性。middle/between 等关系使用参考物位置证据，不凭空标记出已验证方位。
- 小模型在动作打分时接收真实当前 RGB 和至多三个相关地图实例图像，记录面板、实例、候选字母及证据引用；历史观测不是当前视野。评测日志保留 semantic_retrieval、embedding、task_queries、rgb_frame_at_decision、visual_input 及实际 token、耗时、显存统计。采集文件需可由冻结地图 capture_root 访问；缺失历史图片时仍用当前 RGB。
- 候选分组/数量及排序政策、STOP 的 raw-logit 选择和失败纠错策略未修改；新增任务相关实例落脚点时结束当前宏动作并重新决策，沿途持续感知不以地图中已有一个同类物体为终止条件。需要在实际 9B GPU 和新版地图上重新跑同一评测划分；离线测试不证明 SR 提升。

### SAM 3.1 物体词表与语义隔离

新建地图 `source.object_vocabulary_protocol=atomic_objects_text_prompt_v1`。
`mapping/object_vocabulary.py` 默认使用 45 类核心物品词表，完整词表含 240 类固定名称，`mapping.detector_expand_observed_cues=false`。独立物体由 SAM 3.1 检测，仍经 RGB-D 和实例融合，非物体不生成接近点；GPT 负责区域语义和已有检测的证据复核，默认不从视觉 cues 生成额外物体，也不能新增或重命名物体类别。厨房/浴室橱柜默认统一 cabinet、吉他盒默认统一 box；信箱 mailbox、凳子 stool、扶手椅 armchair、茶几 coffee table 等真实具体标签独立保存。等义别名用于语言检索，父类仅为不确定检索候选，不自动用于更改检测类别或证明子类。GPT 固定模式不补充子类别名。固定词表、实际词表、模式与逐词来源审计随地图记录；支持 45 类高频核心地标 / 195 类补充 / 240 类全表（默认）的独立检测口径，见 [地标分层与排名](core_landmarks.md)。区域名称不进入任何物品词表；仅接纳已核对的 RAM/LVIS/COCO 物品提示词。显式开启混合提示模式可以恢复真实观测 cues 扩展及 GPT 视觉补充；任何模式均不使用测试指令。门和楼梯不再是普通物体，区域连通、实际跨层边和危险区域几何仍保留。独立地垫 mat、长条地毯 runner carpet、门垫 doormat、浴室地垫 bath mat 可以作为物品，但地面整体材质/铺设地毯不作为物体。继承 212 类原有 1,608 个语言词形并新增 54 个，语言词形命中不降；未有官方候选的词只保留语言表示；保持原始模型检测阈值、相机、几何重建和底层控制不变。融合后的类别可靠度使用可配置的独立视角、深度支持和标签一致性门槛，低可靠度保留为候选并标注不确定，不作为普通已验证路线地标。全局区域仍交给 GPT，区域不限制物品类别。参见 [物品识别质量](object_detection_quality.md)。
`rebuild-map --capture <old>/capture --output <new>` 使用已完成采集数据与原几何配置重新构建及复核，避免改变采集轨迹。旧冻结地图保留用于对照，默认 evaluated map_only 策略和可选 extended 的旧 PF 权重保持不变。


### SAM 3.1 语义建图与物品层重放

`map`、`rebuild-map`、`replay-objects` 和 extended 的实时语义检测均使用 SAM 3.1。默认物品词汇为 Core 45 类。先申请 [Meta 权重访问](https://huggingface.co/facebook/sam3.1) 并安装独立环境。物品层重放复用原采集，默认运行有限的 GPT 物品复核。检测对照可加 `--skip-targeted-object-review`。

```bash
bash scripts/setup_env.sh sam31
.sam31/bin/hf auth login
bash scripts/download_models.sh --sam31-only

# 指向冻结地图和对应的 RGB-D 采集目录。
BASE_MAP=/path/to/frozen/map.json
CAPTURE=/path/to/original/capture
for TIER in core full; do
  .sim/bin/python -m cognitive_vln.cli replay-objects \
    --map "$BASE_MAP" --capture "$CAPTURE" --config configs/main.json \
    --current-vocabulary --vocabulary-tier "$TIER" --detector-backend sam31 \
    --output "artifacts/sam31-replay/$TIER"
done
```

使用同一 648 原生 RGB 渲染（由配置决定）、同一采集位姿与深度、同一核心 45 / 完整 240 个固定物品提示词。选择 SAM 时，网络输入独立为 1008、FP16，每张图像只缓存一次视觉特征，8 个词一批，最低检测置信度从 0.20 提高到 **0.50**。不同模型的分数不具有同等校准含义。

- 单帧掩码：不同提示词 IoU ≥ 0.90 去重；同类别 IoU ≥ 0.70 或交集占较小掩码面积 ≥ 0.90 去重。优先保留高置信度掩码；被抑制的提案、原因、IoU 和包含率可审计。每图最多 45 个保留实例。
- 三维实例融合：统一使用 [MaskClustering 多视角掩码图融合](mask_graph_fusion.md)。每个 SAM 掩码独立反投影为有深度证据的表面，通过跨视角可见性与共同包含关系融合，不再按相同类别和固定中心距离进行合并。保留原始观测、来源 ID、合并支持视角和冲突审计。

**轻量 GPT 复核与高层节点。** 根据此前单场景全量官方实例空间比对与人工图像审计，SAM 优先复核 13 类：desk、bench、sofa、bathtub、stool、curtain、mirror、cabinet、bed、coffee table、table、plant、toilet，以及置信度 ≥0.50 但多视角证据仍为候选的核心物品。风险名单只用于排序，不作为禁止识别的规则。先完成 MaskClustering 实例融合再按实例复核；默认最多 4 次 GPT 请求，每次 12 个实体，每个实体最多 2 张真实视图（标注原始掩码轮廓并显示全图和局部裁剪）。配置位于 `targeted_object_review`。GPT 只可 confirmed/rejected/uncertain，不能新增、改类别、改坐标、改区域或拓扑；误识别从活动物品层移除并记入审计。没有 API 或超出预算的高风险核心物品暂保留为局部候选，不伪造确认。完整建图的原有 GPT 区域/几何审核保留，物品审核范围也缩小为优先候选。

核心 45 类词汇直接决定物品层高层地标资格：位置可靠、存在真实可达接近点、检测具备可靠多视角证据或 GPT 已确认，且不处于待复核高风险状态。每个合格地标最多一个高层接近点，允许多个地标共享已有节点；非核心物品保留局部接近点，不单独提升高层节点。区域代表点、几何关键点、门口及跨区连接、楼梯连接、1.25 m 图距离覆盖补充节点先独立确定为 base_nodes，再附加可靠核心物品对应的 object_nodes（可共享已有 base 节点）。物品增删不会挤走非物品锚点；物品重放保留上一张图明确的非物品锚点和门口阈值点，旧图缺少来源字段时根据原物品接近点与几何规则恢复。旧高层图原有区域代表节点与底层几何不删除；在 source.high_graph_object_replay_audit 记录旧图可保留锚点、当前两类节点数量与移除的旧高层节点，标明历史来源是否推断。当前固定词库重放自动启用此分层，即使旧冻结地图没有该协议。

输出 `detections.jsonl`、`objects-3d.json`、`vocabulary.json`、`comparison.json`、`map.json`、`spatial-merge-audit.json` 及模型日志。空间合并审计包含合并前后数量、每簇保留 ID 和原始 ID。GPT 复核输出 `gpt_object_review/audit.json`、实际图像及请求响应；记录复核状态、实际复核数量、未复核数量和错误。记录权重 SHA256、模型版本、实际词表、输入大小、抑制和超限数量。比较时报告正确/错误/无法判断、漏检和重复实例，不能以置信度或检测数代替人工准确率。第一次建议单跑 core 后再决定是否测试 full。

### 建图性能：关键帧、增量融合及路线复用

- 每次前进 0.25 m 仍融合四向 RGB-D、模拟测距及向下深度，检查实时碰撞、净空、危险边界与实际位姿。原地转向保留每个原生 15° 动作和预算记录，默认仅在目标朝向采集并融合完整数据；`capture_each_action=true` 可恢复逐转向采集用于消融。Habitat 原生 step 仍渲染传感器，中间转向不再解包所有点云。
- 同任务、完全相同的位姿和 RGB/深度/点云内容可引用此前的真实采集；不同视角、变化的观测及独立基线不跳过。重复引用不会增加几何投票。
- 地面中值和高度支撑按受影响的栅格/列更新，未改变的高度层复用栅格；有新证据的层仍执行精确净空和缺失地面边界计算，不用近似局部栅格替代安全判定。平地通过实时局部守卫，高差才运行高度通行例外；高度入口预筛除不能形成真实水平支撑的端点，并保留旧未解决入口。
- 单目标路径在世界坐标系中复用；每步按最新安全栅格验证剩余路径并检查下一步足迹，失效、偏离或终点核验才重新生成路径。仍禁止利用官方 NavMesh 查询探索目标/路线。
- 默认自动环顾间隔 0.75 m、至少两条未知射线、每站最多两个方向、任务转向环顾预算 35%。每步记录实际证据和剩余可见未知；不把未巡检而非无未知作为完成。GPT 主动选点和主动看向异常边界仍可用。
- 采集检查点 `fusion_checkpoint.json.gz` 绑定场景、几何参数、帧和动作清单，以及原始几何文件的 SHA-256。续采和导出都优先恢复通过验证的检查点。已有通过审计的历史采集可按当前版本重放及重新检查连通性，导出记录原始与重放证据摘要，覆盖标为部分。采集和导出耗时分别记录在 `mapping_timings.json` 和 `construction.json`。

### 透明边界与 SAM 语义重放性能

- 离线建图在同一视角内检查倒影。SAM 去重后，每个保留掩膜同时检查主类别、同掩膜备选类别和材质提示。镜子、电视、显示器、所有玻璃材质（含词表中映射为 `glass` 的别名）及明确的强反光材质（`specular`）均可提供反光面线索。即使 `mirror` 被 `glass display cabinet` 抑制，仍保留两条线索。备选标签不会额外生成实例，也不会给无关类别增加单点定位资格。
- 同一视角内，单个反光面覆盖另一物体掩膜至少 80% 时，在单点定位、三维融合和模型审核前直接丢弃该条观测。拒绝记录包含 `reflection_mask_overlap`、反光面类型和最大覆盖率。掩膜不会与自身比较。其他视角的有效观测继续参与建图，所有观测都被过滤的物体不会生成实例。该规则可能误删透过玻璃可见的实物。未检出反光面的视角仍可能漏掉倒影。

- 玻璃投影以同一行两侧紧邻掩膜的有效深度配对，要求相容深度、稳定的共同支撑、合理投影宽度和近地面的下沿；不能将前景门框与远处窗边连为假墙。拒绝原因、支撑行数、跨度和下沿高度记录在 `hazard_observations.json`。普通窗户不作为玻璃门；缺失证据不等于通行。旧几何检查点版本失效，导出从完整原始 RGB-D/测距、实际行动和标注重放（不要求重新采集）。
- 循环检测只用新增的实际自由/占据/地面支撑坐标计算增益，不把语义危险投票和状态变化当作新几何。同一站默认最多12次决策检查，进入原地恢复后最多再检查2次；更早的无进展/重复动作保护仍然生效。离开站点或发生真实跨层运动重置站点计数。失败保留未解决状态，不假报完成。
- 正常建图先检查传感器地图能否导出，再跑 SAM 3.1。默认只在同高度、相距 0.55 m 内、视线相差 25° 内且 RGB 和深度近似时略过语义视角。任务决策和终点按 0.25 m、15° 保留更密的视角。上下楼和其他几何证据使用完整采集。需要密集采样对照时可用 `--sam31-all-views`。
- 正常建图按确切图像、模型身份和推理参数缓存成功的 SAM 3.1 响应。模型进程失联时重启并重试当前视角一次，恢复过程中可用 `--resume` 继续复用已完结的推理结果。采样数量、模型调用和缓存命中写入 `construction.json`。
- 正式配置不再按统一 3 m 射线距离截断物体（`mapping.object_evidence.sam31_max_range_m=null`）。SAM 输出轮廓在真实 RGB 分辨率栅格化后，小于整图 0.3%（`min_mask_area_fraction=0.003`）直接过滤，达到阈值则继续原有有效深度、Quality 局部三维连通表面去噪（最少9个有效深度像素、25%支持、小连通分量过滤）、反射检查及 MaskClustering。语义关键帧检查全图而非仅近景。原始深度传感器量程、导航安全、官方 SR@3m 不变。历史保存的 3m/面积不过滤配置也不会重新激活旧逻辑；旧算法仅在历史 Git 提交中。
- 默认在输出同级 `sam31-view-cache` 缓存确切输入 JPEG SHA256、模型元数据和检测参数对应的原始响应，可用 `--sam31-cache-dir` 指定独立目录；图像、模型、类别或参数变动后不会命中。缓存原子写入，可在中断后用新输出目录重放；不复用未经身份验证的历史检测。 `comparison.json` 报告原始/重复/冗余/选中视角、模型调用/缓存命中和采样/渲染/推理/融合/审计写入分别耗时。
- 官方 `semantic/replay_objects.py` 是冻结几何上的物体重放，不改变玻璃边界或触发在线探索；要修复旧几何需先使用新版原始证据导出流程，不能以重放物体代替重建错误几何。

### GPT 主动几何纠错

- 在线阶段的修复目标在图上以橙色 R 编号标出。GPT 用 `REQUEST_SURVEY` 选择目录中的 `repair:<id>`，对水面复核附上 `navigation.observations.repair_verdict`。程序检查证据、重新计算几何并返回结果。
- 玻璃修正撤销被选栅格上的指定原始视图投票，保留原始深度和其他视图投票；新独立玻璃观测可重新形成有效边界。RGB-D 墙体修正只接受有实际地面和射线冲突、当前图像深度匹配、且无雷达命中、真实碰撞或落差的栅格；后续新增障碍命中自动取消覆盖。黑块、未知、其他危险种类、实测碰撞及跨层连接不可任意修改。程序重新计算净空和连通性，而非直接填充可通行区。
- `geometry_repairs.jsonl` 立即记录接受、拒绝、源视图、理由、修改前后连通面积和精确栅格；原图与地图分别存档，`geometry_repair_audit.json` 在采集检查点和导出时保存全部有效纠错记录。纠错同时进入决策轨迹；新检查点与原始证据重放都保留同一修改。仅真正增加连通区时重置循环恢复。

### GPT 等待与续建

- Codex 直连模式会在当前阶段写 `teacher_status.json`，包含等待状态、请求路径和等待时长，日志每分钟报告一次。写入不完整的 JSON 可以直接修正回复文件。API 模式遇到短暂网络故障会在配置的请求预算内重试。
- GPT 请求失败后保存已采集的观测、动作和最后位姿。`map --resume` 从中断的任务阶段继续，保留固定任务顺序和原动作记录。



### 单点语义地标的定位与审核

固定词表 SAM 只对镜子、玻璃和透明塑料走单点定位。薄型、水平、竖直、小型、灯具等风险属性只供审核参考。
其余候选必须通过普通深度质量检查，失败时按原原因拒绝。单点使用掩膜内或紧邻掩膜的真实深度采样，
没有可用测量就拒绝。这个粗略位置没有表面权重，不进入 MaskClustering。

实例审核后按最终类别检查单点资格。镜子保留单点，同一类别与原有桌类兼容范围内的透明材质提示仍有效。
鱼缸改为画等跨类修正不能继承旧类别的玻璃提示。此时使用冻结的原始掩膜、相机和深度重新执行普通表面准入，
仅凭通过检查的实测表面建立三维实例。无可用表面时保留审核证据，导航地图排除该实例。
没有原始深度目录的后期更名也不能沿用失效的单点。

### 特殊玻璃单点与 SAM 并行预热

正式固定词表 SAM 预取对每个 lazy worker 依次执行第一个实际未缓存任务，
完成后释放空闲 CUDA allocator 缓存，再并行处理其余任务。已缓存任务不重复推理；
预热失败的任务保留给原有顺序准入流程。预热耗时、任务数和错误记录在
sam31-prefetch.json。该优化不改变词表、NMS 或掩膜准入。

仅明确 glass 材质且采用单点模式的候选按同类别、同楼层、水平距离
不超过 3 m 去重；GPT 审核前、冻结地图重放以及最终区域划分后均使用
同一距离规则，不再按空间格或整个房间归并。双方有粗略 XYZ 时比较真实
前景点，否则比较实际观测位姿（仅为近似，不写成物体 XYZ）。每个合并组
的原始空间证据须两两满足距离约束，防止近邻串联；无法确定楼层或距离时
保留独立候选。合并审计保留原始 ID、空间证据和视图，不影响普通实测物体
或材质未知候选。空间近似不等价于物理实例计数。单点最多绑定一个已有安全节点。
优先选择水平距离 3 m 内的同区域同层节点。单点与节点之间不限制高差，楼层仍由观测所在层确定。
节点自身必须可停、可通行且有相邻边。按代表定位点优先、其他实测点按深度支持像素数降序的顺序检查。
地面上的家具、未知格和不可停车格不阻断物体关联。若到实测点之间有墙面，则尝试同层同区的其他节点或实测点。
缺少定位点或所有合格连线均穿墙时，历史拍摄位置只供观察。关联不证明可见或到达，不能作为通行边。

相机建图在几何图完成后，从当前高度层的深度观测单独估计墙面。占用列在机器人高度范围的下、中、上三段
都有返回点且有相邻同类列才记入 `binding_walls`。墙上物体可以接触终点格。遮挡、稀疏深度或高柜可能造成漏判和误判。
此掩码只用于语义绑定。安全停靠、实际路径、支撑边界和避障仍使用原始通行条件。

所有可信的三维实例都可在已有节点上补充接近点，物体大小和类别不限制方向数。
保留原有观测主节点的判定。补充节点须在同层同区，可停、可通行、可达，到实测表面的
水平距离不超过 1.1 米，连线不能穿墙。补充观测点同样要检查通行条件。
同区的独立薄面在词表中须映射到主体类别，且仅匹配一个可信三维主体，才能补充主体的
实测表面。沿薄面长轴按 10 厘米分段，至少半数分段有距主体 20 厘米以内的接触点。
只用接触分段作为终点，节点到主体和薄面都须满足距离限制。两者各自保留实例身份。

接近点去重统一在导航地图导出时执行。观测、几何补点和方向补充阶段保留合格候选。
每个节点对规范化名称相同的物体只选一次，依次比较验证状态、定位质量、观测数、
属性数、表面距离和主节点标记。每个实例在胜出的节点中按到物体中心的水平距离由近到远
选点，同层与已选方向夹角不超过 35° 的候选舍弃。若已确认实例失去全部候选，则保留一个合格接近点，允许同名物体共用。
单点地标沿用至多一个安全接近点的规则。
门槛等结构绑定不参与这次竞争。无近点的可信物体可保留同区不穿墙的最近参考点，不能据此认定到达。最终没有接近点或门槛绑定的实例从导航地图中删除，
同步清理节点、区域、关系和路线事件中的引用。原始观测、审核记录和底层通行图保持不变。

导航地图在节点内同名去重后，根据每个物品最终保留的节点确定区域。所有节点都属于同一区域时，
物品直接归入该区。节点跨区时，优先采用物品三维位置在候选区中唯一命中的几何区域。
没有唯一命中时，比较物品中心到各候选区最近绑定节点的三维直线距离，取距离最小的区域。
距离相同或缺少必要坐标时保留未定状态。这个步骤不请求 GPT 复核，不使用拍摄位置投票。
导出时同步更新区域和父区域的物品列表，删除与新归属冲突的旧归属关系。该规则只决定导航
归属，不移动物品，不调整房间边界，也不反过来改变接近节点。

最终导出先检查三维反光面，再检查相邻节点上的同名实例。两步均直接移除落选实例，
不转移或重新分配接近点。原始测量和审核证据保留，门槛绑定不参与过滤。

- 对镜子、显示屏、玻璃和强反光材质的实测表面，使用至少 48 个去重的 2.5 cm 体素拟合平面，
  排除线状和非平面几何。目标至少有 12 个实测体素，且至少 80% 的目标体素须在同一平面
  5 cm 以内，并在该反光面的实测点 5 cm 以内，或投影进其原始掩膜且与该帧深度一致。
  只有反光面比目标大且反向覆盖不足 80% 时才移除目标。单点不能提供平面，也不会仅因
  靠近平面就被删除。贴在同一表面上的真实小物品仍有误删风险。
- 在同区域、同楼层、同规范化名称中优先选有验证表面的实例，随后偏好普通三维定位、
  畅通单点、更多观测和更多保留的绑定。按该顺序分组，组内任意两实例的中心水平距离
  不超过 1.5 m，且至少一对接近节点之间同层双向最短路都不超过 1.5 m。
  同时符合多个组时选中心最近的代表。每组只保留首个实例。相邻的真实同名物体也可能被
  归为一个导航地标。导出结果记录已应用的规则，重复导出不会对剩余代表再次聚类。


### 历史完整采集：离线 SAM-only 重放

运行 python -m scripts.replay_historical_sam --capture OLD/capture
--config configs/main.json --output NEW。复用密集历史 RGB-D，按现有 H3
窗口重新筛选，使用正式 select_adaptive 匹配和筛选本地校准真实照片。
独立实验目录保存语义采集清单，原始几何检查点仍在旧清单上验证。
标准 replay-objects --freeze-only 执行 SAM 双 worker、准入、MaskClustering、
玻璃单点距离去重及实例证据冻结。只复制已采集 RGB 字节，不重新渲染，
不加载 Qwen/GPT，不新探索。objects/frozen_instances.json 和
objects/instance_label_evidence 是未审核的候选，不能作为正式语义地图。
summary.json 记录阶段耗时；原始捕获目录不修改。


历史重放默认 --selection-mode joint 与在线 Recorder 共用 original-first H3 窗口：
先从所有实际观测匹配本地校准真实照片，按真实照片优先联合覆盖选取，
模拟照片仅补充不足的表面、方向与弱深度视觉证据。--selection-only 可先测
CPU 选图数量与相对于原始模拟观测体素的覆盖率；--selection-mode legacy
保留旧的先筛模拟再补真实照片对照流程。几何覆盖率并非语义召回率。


真实照片联合选图 v2：基于校准相机光轴在 Habitat Y-up 坐标的仰角，
默认排除大于20度的原始实拍照片（matching 前，不影响机器人深度或历史图像）。
水平与俯视照片保留原有低深度 RGB 保障、标定匹配及多方向机制。
H3 局部98%覆盖目标仅由机器人实测窗口体素构成；真实照片额外体素不产生
当前几何选择收益。候选以共同目标的模拟 H3 权重比较绝对边际收益，
真实照片仅有1.10倍可配置排序偏好，而非绝对优先；纯模拟选择逻辑不变。
全量已观察账本继续保留用于审计/恢复，不等于必须覆盖的目标。
该偏好和角度过滤是项目适配，需跨场景验证，不保证固定照片数量。


Global semantic refinement (before SAM): retain the original online H3
ledger, prune only a separate semantic selection overlay after capture.
One measured point per robot-observed H3 voxel is the fixed global target.
Use the existing OpenMask3D visibility projection port to certify measured
depth agreement, even where native and rendered voxel indices differ.
Exact independent camera-to-surface ray pairs preserve multiview support;
reverse-delete across windows with cumulative 99.5% surface, 98%
independent, 95% per-removed-view local coverage retention. Reuse existing
aligned RGB comparison: native images may be visually explained only by
native images; simulated images can be explained by measured native overlap.
Require 85% of all sampled pixels explained (invalid depth is not fabricated);
protect existing weak-depth RGB-only selections. Re-certify prior removed
views if a witness is removed. No station quota, no fixed image budget.
These are project-adapted conservative defaults, not a semantic recall guarantee.
Audit per-photo geometry, visual witnesses, before/after counts and coverage.
Historical replay --compare-simulator-baseline measures pure H3 reference
on exactly the same projected target; --no-global-refine is the online-only
ablation. Production applies refinement only at an exportable final capture
checkpoint. Raw geometry and acquired image bytes stay unchanged.

The pure-simulator comparison checks retained identities of reference surface and independent-direction voxels, not merely matching coverage counts. A reference deficit is explicitly reported as reference_coverage_pass=false. The online capture checkpoint is written before optional global refinement so interruption cannot lose acquired task records.


Historical SAM continuation: --reuse-selection points at a completed joint
selection output and validates exact source sensor records, source trace,
selected RGB-D availability and counts; no capture copy or selection rerun.
--reuse-geometry accepts only the no-detector validated geometry export of
the same historical capture/trace/scene. Both inputs are read-only.
Original photo matching now uses per-scene bounded depth (256 images by
default, about 1.25 GiB float32), exact calibrated sample and native H3
feature caches. Simulator overlap samples are computed once per query.
No matching/selection threshold, pose filter, or GPT evidence rule changes.
Cache hit/miss and per-stage timings are exported in original-photo audits,
including during actual GPT mapping checkpoints. No saturation skipping.


### Full H3 acquisition with joint instance fusion (default)

Keep all simulator H3 keyframes; calibrated native views are supplements, never replacements. Disable global reverse-delete by default. Historical reselection has no default photo count gate; an optional `--max-photos` remains a review gate. When refinement is disabled the replay verifies exact equality of selected simulator IDs with the independent H3 reference.

The default `mapping.render_primary_instances: false` restores the historical joint MaskClustering graph and joint point/glass deduplication, with the existing geometry and cross-source review policy. This isolates the effect of retaining more simulator photos without changing the primary clustering algorithm. The experimental source-separated fusion and expanded identity-review policy remain available by explicitly setting `render_primary_instances: true`; their accuracy has not been validated. Compare on the same selected images and SAM cache before deciding whether to enable that policy.
