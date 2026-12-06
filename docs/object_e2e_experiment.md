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
# 同一个输出目录和同样参数继续完整实验（默认三条实验臂）
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${BASE[@]}" --stage full
```

默认按原相机位姿重新渲染 648 RGB（设置取 configs/main.json），沿用原始注册深度，不重新执行导航。若该场景已保存对应的高清 detector RGB，可在两步中都加 `--frozen-rgb "$(dirname "$MAP")/detector_rgb"`，严格复用同 capture 的 RGB 字节（默认所有选中照片须存在）。照片目录须确实由同一 capture 产出；文件命名/尺寸本身无法证明位姿正确。若允许不齐时使用原始 RGB，加 `--allow-archived-rgb-fallback`；更建议先统一高清图像。也可在两个命令中明确加 `--archived-rgb` 直接使用采集 RGB，完全不依赖模拟器重渲染。不要复用标红框/裁剪后的物体审核图代替原始 RGB。更换照片来源或核心配置请创建新 OUT。

Qwen 与 SAM 串行加载，避免显存冲突；同一 OUT 重新执行可复用该实验的新 Qwen/SAM 请求缓存。完成后每条实验臂分别审核。默认启用现有 GPT 配置与认证（MAP_LLM_API_KEY/OPENAI_API_KEY 或项目交互接口）；未配置或审核异常会明确记录 pending/unavailable。调试时可加 `--skip-gpt`（不将要求外部审查的对象认证为成功）或 `--stage geometry`（到三维融合为止）。实际模型 Python/权重可通过 `--model-python`、`--model-root`、`--detector-python`、`--detector-weights` 或配置文件指定。

## 三条核心实验臂
| 名称 | 深度 | 融合 | 复核 |
|---|---|---|---|
| baseline | 配置中的距离/面积规则 + 全局中值（旧实验为 3m、面积不过滤） | 当前 MaskClustering | Qwen + GPT + 有实测证据的组级复核 |
| quality | 传感器有效深度 + 投影采样质量 + 局部三维连通去噪 | 当前 MaskClustering | 同上 |
| scene | quality 同样的输入 | 独立 RGB-D 场景表面 + 共视投影 + MaskClustering + 疑似欠分割保留/恢复 | 同上 |

固定 Qwen category inventory、SAM 输出、相机参数和 2.5cm 体素；不同臂允许接受/丢弃不同掩膜，不能冻结已接受掩膜来测试深度过滤。所有分支重新执行终审、各阶段结果均导出。另用同样 REFS、另一个 OUT、`--model Qwen3.5-9B` 可做 9B 端到端对照；`--review-model Qwen3.5-9B` 只更改实例审查模型，不能与全流程模型对照混记。

## 参考实现与参数来源
- [MaskClustering (CVPR 2024)](https://github.com/PKU-EPIC/MaskClustering) eb2d41c: `utils/mask_backprojection.py` 从独立场景点云做球查询、DBSCAN 去除小分量；参考3cm关联半径和20%分量准则、`graph/construction.py` 30%可见/80%包含/90%一致性。原始方法以实体级分割为假设，Qwen引导SAM的部分掩膜不能直接套用删除规则。
- [OpenMask3D (NeurIPS 2023)](https://github.com/OpenMask3D/openmask3d) 3bc3fc5: `mask_features_computation/features_extractor.py` 的 PointProjector 可见性、深度遮挡、按可见面积选照片。现有实例证据选择已考虑覆盖/互补视角；新增场景融合直接核验真实深度。
- [Open3DIS (CVPR 2024)](https://github.com/VinAIResearch/Open3DIS) bc2a3b3: `open3dis/src/mapper.py::compute_mapping_torch` 深度一致性。这里实现的是本项目的 RGB-D 适配，不等于已跑通上游 Open3DIS 的超点/3D proposal benchmark。
- [RealSense 深度精度文档](https://dev.realsenseai.com/docs/intel-realsense-self-calibration-for-d400-series-depth-cameras/): 实物传感器误差应按重复测量校准（配置 `--sigma-constant`、`--sigma-quadratic`，sigma(z)=a+b*z²）；仿真默认0噪声项，但有体素/像素量化。代码用实际3D邻点间距和采样尺度识别深度不连续，保留连续斜面；9像素是本轮小件分辨率试验参数（不是论文声称的通用阈值）。传感器物理测量边界仍保留。对真实 D405/D435i 不应照抄仿真的10m上限。

## 输出和审核
- manifest.json 固定视角、RGB/深度哈希和参数；views-*.jpg 样本总览。
- shared/vlm_discovery.json、shared/inference.json、shared/mask-index.json、shared/mask-overlays/*.jpg：原始库存、SAM、掩膜稳定ID，含无匹配类别或发现失败记录。原始视觉识别阶段不会读人工答案。
- 每个臂 raw-instances.json、admissions.json、fusion.json、fused-instances.json：保留被过滤/合并的来源。scene 分支疑似欠分割掩膜只能在唯一测量支持下恢复；否则保留待审而不是直接删除。
- review/annotation_audit.json 和 pending_landmarks.json：逐个实例的 Qwen/GPT 独立结论；group-review/audit.json：仅当实际表面双向重叠或至少两个不同原观测提供共同整物掩膜证据时允许进入组审核，GPT 不能仅凭邻近同类或传递链强行合并。
- provisional-objects.json、before-group-objects.json、objects-3d.json：逐阶段的验证对象位置、实测近似占地、可见视角的相机位置、原mask ID。最后一份不包含仍需外审对象。位置/占地仅代表已测表面，未知区域不凭语义补齐。此次未修改可达点生成；导航可达性需在完整地图的实际几何上另外验证。
- fused-instances.ply、objects-3d.ply 及 *.index.json：按实例着色的真实测量体素点；scene/scene-cloud.ply 为完整观测场景点云。用 CloudCompare/Open3D 核对物体是否实际融合。
- summary.json：各阶段计时和调用/掩膜/实例统计。结果数目和模型自己输出的置信度不代表准确率。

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
