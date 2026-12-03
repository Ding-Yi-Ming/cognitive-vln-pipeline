# Cognitive-VLN

持久 RGB-D 地图驱动的视觉语言导航原型。Habitat 中实际执行动作并保存占据栅格、有向拓扑、地标与路径事件。评测加载冻图，由确定性程序匹配位置、构造并筛选候选、处理任务阶段和执行动作。Qwen3.5-0.8B 只对有限候选字母取 logits，规则打分器可独立运行。

## V3 统一证据地图

V3 复用 V2 的底层几何图，补充区域、空间关系及可达目标位置。远距离同时检索区域连接和关键拓扑节点，接近目标后加入精细落脚点。构建、评测及打包见 [V3 说明](docs/v3.md)。

新增 [R2R-CE 官方参数、随机任务局部建图、最后全图补漏和连通性审查](docs/v3-official-mapping.md)：随机任务局部补漏、可推迟的开放边界、最终全图补漏及证据审查，官方地图仅用于冻结后的独立评价。

## V2 分层地图

同一 Habitat 场景运行五个建图任务，冻结一张可复用地图后评测其余路线。V2 支持 640×480 前向或四方向 RGB-D、0.1 m 净空栅格、覆盖全部已观测可通行区的底层图和动态证据检索。入口、协议和产物见 [V2 单场景五任务说明](docs/v2-one-scene.md)。

## 环境和资源

仿真使用 Python 3.9、Habitat-Sim 0.3.3 headless EGL 和 NumPy 1.26.4。Qwen 和 YOLOE 使用独立的 Python 3.12 环境、PyTorch 2.8.0/CUDA 12.8 和 Transformers 5.3.0。

```bash
scripts/setup_env.sh sim
scripts/setup_env.sh model
scripts/download_models.sh
```

已有环境、数据和权重可直接复用。将 Matterport3D Habitat 示例场景放在 `data/mp3d_example/scenes/mp3d/17DRP5sb8fy/`，包括同名 GLB 与 NavMesh，并在场景配置根目录保留配套配置。放置 R2R-CE v1-3 `train.json.gz` 和预处理版 `train_gt.json.gz`，文件路径见 [默认配置](configs/persistent-pipeline.json)。 [Habitat 数据说明](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset) · [R2R-CE 数据](https://jacobkrantz.github.io/vlnce/data)

## 运行

```bash
SIM=.sim/bin/python
$SIM -m pytest -q
$SIM -m cognitive_vln.cli pipeline inspect-env
$SIM -m cognitive_vln.cli pipeline build-map --teacher mock --tasks 1 --output artifacts/smoke/maps
$SIM -m cognitive_vln.cli pipeline validate-map artifacts/smoke/maps/snapshot-01/map.json
$SIM -m cognitive_vln.cli pipeline visualize-map artifacts/smoke/maps/snapshot-01/map.json --output artifacts/smoke/map.png
$SIM -m cognitive_vln.cli pipeline run-student --maps artifacts/smoke/maps --budgets 1 --output artifacts/smoke/student
```

在持久 tmux 会话中运行 `scripts/run_persistent_pilot.sh artifacts/pilot` 可执行 A–F 消融和 0/1/3/5/10 回合地图对照。追加 `--scorer rules` 使用纯规则打分。真实 GPT 建图必须配置模型、凭据和正数请求上限，并显式选择 `--teacher gpt`。默认配置使用 mock Teacher 作闭环验证。

无仿真资源时，用 `python -m pip install -e '.[test]'` 运行离线测试。场景、权重、缓存、运行产物和本地凭据由本地环境提供。地图格式、Teacher/replay 协议与评测定义见 [实验协议](docs/persistent-pipeline.md)。
