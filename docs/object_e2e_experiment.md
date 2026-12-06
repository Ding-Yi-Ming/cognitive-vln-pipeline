# 小样本完整物体建图实验（独立实验入口）

## 目的
冻结传感器输入，从真实观察重新运行 **Qwen 开放词汇类别发现 → SAM3.1 只分割 Qwen 发现的类别 → 逐掩膜深度定位 → 全局 MaskClustering → Qwen 实例审核 → GPT 疑难复核 → 有度量证据的 GPT 实例身份复查**。不使用旧模型预测、旧实体、官方语义标签、GT mesh 或评测轨迹。仿真使用 Habitat 原采集的相机位姿和光学轴 Z 深度；不是实际硬件采集结果。输出独立对象地图，不改变正式导航/建图配置。

## 固定测试集
`configs/experiments/17DRP5sb8fy_objects_80views.json` 为从之前 17DRP5sb8fy 真实采集帧清单选出的 80 个不同相机位姿：西侧休息区、床区、东侧休息区、走廊开关区域各20个。中心坐标只是选样帮助，不是物体真值；已检查 ID 存在于之前导出的地图相机清单，仍需在服务器核对原照片是否真的覆盖目标。样本是难例开发集，不作为总体准确率测试集。若更换 capture，不能直接复用旧 ID，使用 `--center X Y Z`（可以重复）或 `--count 64 --zones 2` 自动选择附近相互关联、位姿互补的视角。所有输入须来自原 mapping split。

## 在 A100 执行
从仓库根目录运行。下列路径对应此前 2026-12-05 原采集记录，若服务器路径不同请换成实际目录；`MAP` 必须引用同一个 capture，实验不读取其旧预测。

```bash
git pull --ff-only origin main
CAP=artifacts/scene1-continuation-20261205/capture
MAP=artifacts/scene1-latest-3f1d59e/map/map.json
REFS=configs/experiments/17DRP5sb8fy_objects_80views.json
OUT=artifacts/object-e2e-80-qwen27b
export CUDA_VISIBLE_DEVICES=0
BASE=(--capture "$CAP" --map "$MAP" --refs "$REFS" --output "$OUT" --model Qwen3.8-27B)
# 先冻结小样本并核对 views-*.jpg。不会加载模型。
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${BASE[@]}" --stage prepare
# 同一个输出目录和同样参数继续完整实验（唯一正式 Quality 流程）
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${BASE[@]}" --stage full
```

默认按原相机位姿重新渲染 648 RGB（设置取 configs/main.json），沿用原始注册深度，不重新执行导航。若该场景已保存对应的高清 detector RGB，可在两步中都加 `--frozen-rgb "$(dirname "$MAP")/detector_rgb"`，严格复用同 capture 的 RGB 字节（默认所有选中照片须存在）。照片目录须确实由同一 capture 产出；文件命名/尺寸本身无法证明位姿正确。若允许不齐时使用原始 RGB，加 `--allow-archived-rgb-fallback`；更建议先统一高清图像。也可在两个命令中明确加 `--archived-rgb` 直接使用采集 RGB，完全不依赖模拟器重渲染。不要复用标红框/裁剪后的物体审核图代替原始 RGB。更换照片来源或核心配置请创建新 OUT。

Qwen 与 SAM 串行加载，避免显存冲突；同一 OUT 重新执行可复用该实验的新 Qwen/SAM 请求缓存。完成后只运行正式 Quality 审核。默认启用现有 GPT 配置与认证（MAP_LLM_API_KEY/OPENAI_API_KEY 或项目交互接口）；未配置或审核异常会明确记录 pending/unavailable。调试时可加 `--skip-gpt`（不将要求外部审查的对象认证为成功）或 `--stage geometry`（到三维融合为止）。实际模型 Python/权重可通过 `--model-python`、`--model-root`、`--detector-python`、`--detector-weights` 或配置文件指定。

若已有旧三臂实验的 `manifest.json`、`shared/inference.json` 和原始 RGB 文件，可指定 `--reuse-inference "$OLD_OUT"` 与**新的** `--output`，保持相同 capture、map、refs、模型以及 RGB 来源参数，跳过 Qwen 类别发现和 SAM 分割，直接按正式策略从原始深度重新投影。旧终审标签不复用（新簇可能不同）。该入口校验原始 manifest、capture/相机/深度/RGB 哈希和实际推理模型；不匹配则拒绝，不会静默切换模型。

## 唯一正式方案：Quality
SAM 掩膜按原始 RGB 前景像素面积过滤（小于0.3%直接丢弃，等于保留），使用与正式建图完全相同的 World.detect：传感器有效深度、Quality 局部三维连通分量去噪、MaskClustering 2.5cm 表面融合。无统一观测距离上限。原 Baseline、Scene 及其运行参数已删除；历史报告仍可读取。结果固定写在 quality/ 下，manifest 记录新协议，旧三臂输出目录不覆盖。Qwen 独立审核，GPT 复核有疑问以及现有策略规定的重要物品；无 GPT 时明确标记待审，不把它们伪装成已确认。
另用同样 REFS、另一个 OUT、`--model Qwen3.5-9B` 可做 9B 端到端对照；`--review-model Qwen3.5-9B` 只更改实例审核模型。

## 参考实现与参数来源
- [MaskClustering (CVPR 2024)](https://github.com/PKU-EPIC/MaskClustering) eb2d41c: `utils/mask_backprojection.py` 从独立场景点云做球查询、DBSCAN 去除小分量；参考3cm关联半径和20%分量准则、`graph/construction.py` 30%可见/80%包含/90%一致性。原始方法以实体级分割为假设，Qwen引导SAM的部分掩膜不能直接套用删除规则。
- [OpenMask3D (NeurIPS 2023)](https://github.com/OpenMask3D/openmask3d) 3bc3fc5: `mask_features_computation/features_extractor.py` 的 PointProjector 可见性、深度遮挡、按可见面积选照片。现有实例证据选择已考虑覆盖/互补视角。
- [Open3DIS (CVPR 2024)](https://github.com/VinAIResearch/Open3DIS) bc2a3b3: `open3dis/src/mapper.py::compute_mapping_torch` 深度一致性。这里实现的是本项目的 RGB-D 适配，不等于已跑通上游 Open3DIS 的超点/3D proposal benchmark。
- [RealSense 深度精度文档](https://dev.realsenseai.com/docs/intel-realsense-self-calibration-for-d400-series-depth-cameras/): 实物传感器误差应按重复测量校准（当前使用仿真零噪声模型，实际部署前应标定传感器）；仿真默认0噪声项，但有体素/像素量化。代码用实际3D邻点间距和采样尺度识别深度不连续，保留连续斜面；9像素是本轮小件分辨率试验参数（不是论文声称的通用阈值）。传感器物理测量边界仍保留。对真实 D405/D435i 不应照抄仿真的10m上限。

## 输出和审核
- manifest.json 固定视角、RGB/深度哈希和参数；views-*.jpg 样本总览。
- shared/vlm_discovery.json、shared/inference.json、shared/mask-index.json、shared/mask-overlays/*.jpg：原始库存、SAM、掩膜稳定ID，含无匹配类别或发现失败记录。原始视觉识别阶段不会读人工答案。
- quality/ 下 raw-instances.json、admissions.json、fusion.json、fused-instances.json：保留被过滤/合并的来源。admission-policy.json 记录实际执行的面积/深度规则和剔除原因。
- review/annotation_audit.json 和 pending_landmarks.json：逐个实例的 Qwen/GPT 独立结论；group-review/audit.json：仅当实际表面双向重叠或至少两个不同原观测提供共同整物掩膜证据时允许进入组审核，GPT 不能仅凭邻近同类或传递链强行合并。
- provisional-objects.json、before-group-objects.json、objects-3d.json：逐阶段的验证对象位置、实测近似占地、可见视角的相机位置、原mask ID。最后一份不包含仍需外审对象。位置/占地仅代表已测表面，未知区域不凭语义补齐。此次未修改可达点生成；导航可达性需在完整地图的实际几何上另外验证。
- fused-instances.ply、objects-3d.ply 及 *.index.json：按实例着色的真实测量体素点。用 CloudCompare/Open3D 核对物体是否实际融合。
- summary.json：各阶段计时和调用/掩膜/实例统计。结果数目和模型自己输出的置信度不代表准确率。

## 观测级审核和修复
Qwen 看常规清晰图、最值得质疑的表面观测，以及其余独立视角缩略图，一次实例审核中输出 `suspect_refs`；不直接修改实体。单个观测有多数表面体素缺少其他观测支持时也主动进入 GPT 队列（仅审核触发，不是删除阈值）。GPT 获得疑问观测对应的原始高清轮廓和对照图，允许返回 `remove_refs`，映射已经实际展示的 view ref 到明确的视觉错误原因，同时给出保留物体的类别和未删除的证据。系统以冻结观测索引、轮廓哈希验证，剔除该掩膜，重算三维位置/占地，并对剩余观测重新跑 MaskClustering 验证身份一致性。若无法证明剩余观测是一个实例，保留待审核而非强行合并、拆分或虚构坐标。后续组级复核不能复用已剔除掩膜。原始证据保持不变，`observation_repairs.json` 记录修改前后位置、观测数量及剔除理由。旧 frozen_instances 没有精确观测绑定，必须用同一原始 RGB-D 及推理缓存重新 freeze 才能执行此类修复。

## 人工真值和评价
在看到预测前，可先用视图总览核对区域、人工记录每张图能看见哪些独立实体（包括模型没有识别的对象）。在 SAM 完成后按 mask-overlays / mask-index 标注每个有效原始提议属于哪个真实物体，或者 null 表示确认误检；不确定项留空/省略。床架和床垫属于同一张床，两个独立坐垫/开关/墙面板分别 ID。同物体位置与粗占地可独立多视角标注（或仅用于评估的独立真值），不得进入推理。把 truth-template.json 复制成 truth.json 并填好：

```json
{
  "objects": {"sofa_west": {"category": "sofa"}, "switch_a": {"category": "light switch"}},
  "view_objects": {"实际帧ID:front": ["sofa_west", "switch_a"]},
  "masks": {"实际maskID": "sofa_west", "确认误检maskID": null}
}
```

可为 object 添加 center_xyz [x,y,z]，footprint_xz [[min_x,min_z],[max_x,max_z]]。独立运行评价，不需重新加载模型：

```bash
.sim/bin/python -m cognitive_vln.v3.object_experiment_eval --output "$OUT" --truth "$OUT/truth.json"
```

evaluation.json 分别报告类型发现precision/recall、SAM的可见物体召回率、各阶段同物体配对精确率/召回率（丢掉的配对也算召回损失）、误并/过分裂、最大簇覆盖率、人工标注范围一对一身份/类别正确性、中心误差/占地IoU。必须关注两沙发/床是否真正合并、开关及近邻小件是否误并；不能通过少输出实现高正确率。80视角难例仅用于开发决策；最终参数冻结后另做独立场景/随机物体验证，不能宣称99%全图准确率。

## 远距离视觉专项对照
另见 [SAM3.1 远距离观测专项实验](sam31_far_observation_experiment.md)。可直接在已完成视觉推理的同一 OUT 上做 CPU 分层审计；新增100视角配置包含20张远景/遮挡挑战照片，正式建图默认值不变。
