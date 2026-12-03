# Cognitive-VLN

当前唯一研究协议：R2R-CE 官方仿真设置、随机任务驱动的 GPT 语义局部建图、最后一次全局补漏、冻结后的统一证据地图导航（支持目标缺失时的现场 RGB-D 补检）。旧实验入口和历史场景专用复核文件不再提供。

详细要求：[当前建图协议](docs/mapping.md)。唯一仓库默认配置：[configs/main.json](configs/main.json)。

## 环境和资源

仿真使用 Python 3.9、Habitat-Sim 0.3.3 headless EGL 和 NumPy 1.26.4。Qwen 和 YOLOE 使用独立 Python 3.12 环境、PyTorch 2.8.0/CUDA 12.8 和 Transformers 5.3.0。

```bash
scripts/setup_env.sh sim
scripts/setup_env.sh model
scripts/download_models.sh
```

已有环境、数据和权重可复用。将 Matterport3D Habitat 示例场景放在 `data/mp3d_example/scenes/mp3d/17DRP5sb8fy/`（含同名 GLB 和 NavMesh），在场景配置根目录保留相应配置。按 `configs/main.json` 放置 R2R-CE v1-3 `train.json.gz` 和预处理版 `train_gt.json.gz`。[Habitat 数据说明](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset) · [R2R-CE 数据](https://jacobkrantz.github.io/vlnce/data)

## 唯一运行入口

在 shell 中配置 `MAP_LLM_MODEL`、`MAP_LLM_API_KEY`（可选 `MAP_LLM_BASE_URL`，参见 .env.example）。以下使用同一套官方配置，无需再指定版本或 teacher/review 模式。

```bash
SIM=.sim/bin/python
ROOT=artifacts/current
# 5 条随机任务 → 最终全图补漏 → 连通几何图 → 自动四维标注 → GPT 增量语义复核
$SIM -m cognitive_vln.cli map --output "$ROOT"
# 冻结后独立评测 20 条留出任务
$SIM -m cognitive_vln.cli evaluate --map "$ROOT/map/map.json" --output "$ROOT/eval"
# 可选：仅在地图冻结后独立对照官方 NavMesh（结果不参与建图）
$SIM -m cognitive_vln.cli reference-audit --map "$ROOT/map/map.json" \
  --navmesh data/mp3d_example/scenes/mp3d/17DRP5sb8fy/17DRP5sb8fy.navmesh \
  --output "$ROOT/reference_audit.json"
```

可用 `map --resume --output "$ROOT"` 继续既定任务序列或处理已采集数据的后续建图阶段，不新选任务、不覆盖已冻结地图。旧中间地图若缺少新版实例融合标记，使用同一采集数据在 `geometry_current` 中重建，不覆盖旧产物。若最终全局探索或 GPT 复核仍发现问题，则不输出最终地图。没有 YOLOE 权重时可加 `--no-detector`；评测可通过 `--weights` 指定小模型权重、`--modes full` 或 `--modes compact` 指定当前证据输入格式。官方参数、种子、探索预算等由同一配置管理。

冻结地图使用 schema 7：净空分水岭式区域划分、自适应跨视角实例融合、原子化语义（短房间类别、可见特征、物体类别及按需属性）、运行时动态组合路径证据。取消独立 GPT 自由文本语义记忆；已有 schema 5/6 冻结图需重新复核生成新版地图。缺失目标的实时补检默认启用，使用实际机器人视野、已有连通接近点与独立任务内语义叠加，不修改冻结地图。YOLOE PF 词表有限；需要指定开放文本目标时，可配置已部署的 `live_semantics.text_prompt_weights`。详见上述协议。

运行时同一 Qwen 小模型在每个任务开始时仅执行一次纯文本结构化检索请求（沿途地标/区域及终点的类别、属性、空间关系和参考物），缓存请求，不再生成显式任务进度或每轮重写查询。程序按真实执行记录维护近期历史和有界采样的早期历史，并根据当前位置、候选路线和缓存查询检索地图证据。每轮小模型仅调用一次，多模态 raw-logit argmax 选择候选字母（含 STOP）。模型可比较当前 RGB 与最多三张按实例 ID 标注的真实历史建图图像（历史图不代表当前可见）。地图保留多个可通行接近点及 RGB-D 验证的物体相对落脚点；未证实的方位不会被标成已验证。日志分别统计一次性解析和导航打分调用；解析无效时使用空查询继续基于原始指令、历史与视觉决策。候选分组、STOP 政策、宏动作执行和缺失终点补检的触发机制不变。此次仅改运行时接口，地图仍为 schema 7，无需重建已经合规的 schema 7 地图。运行新版评测时请使用新的评测输出目录，避免混用不同运行协议的历史结果。

离线测试：`python -m pip install -e '.[test]'` 后执行 `python -m pytest -q`。本项目不将实际数据、模型、运行产物或凭据提交到 Git。
