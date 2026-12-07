# 实例审核：基于实际 RGB-D 的完整视角、非重复表面证据与身份冲突

## 为什么改

17DRP5sb8fy 最新 27B 日志（main 2f83462 的 JSON 修复离线重放，旧模型输出）：
147 个放行候选中，93 个正确独立对象、34 个明确错误、10 个不确定、10 个重复。
34 个明确错误里，25 个需拒绝（背景、反射、物体局部/混合物体等），7 个需归并身份，
2 个仅需改类别。主要问题是物理独立性与实例身份，而非只换更大的分类模型。
全量 GPT 人工式核对有使用官方语义地图，不能当成独立的自动算法准确率。

## 实际上游代码

- [OpenMask3D, 3bc3fc5](https://github.com/OpenMask3D/openmask3d/blob/3bc3fc52693b25668d0e91d55a2ea714544a4749/openmask3d/mask_features_computation/features_extractor.py)：
  `PointProjector.get_visible_points_view` 根据内外参投影点，检查投影深度和实测深度差，
  `get_top_k_indices_per_mask` 按可见点覆盖排序。实际移植投影与深度差核心实现到
  `pipeline/instance_view_geometry.py`。改为 Habitat -Z 前向坐标、流式读取深度，
  误差容许值使用 2.5 cm 体素中心量化误差、像素实际尺寸和可选标定深度噪声；
  不使用固定世界距离截断，不填充 AABB，不借用 GT。
- [OVI-MAP, f8f7bcd](https://github.com/OVI-MAP/OVI-MAP/blob/f8f7bcd0ca8228f6b8b4064f2e29dcee3a502424/scripts/view_selection.py)：
  `update_view_cov_map` 将物体表面方向变成球坐标的占用网格，跳过重复视角。
  实际移植 theta/phi 分箱和重叠门限；使用官方 Replica 的 0.85 视角重叠率、
  32×32 网格（原方法以 256px 深度图 H/8、W/8 为例），不用于过滤掩膜。
  将其适配为逐类别、实际 SAM 测量表面覆盖加权；不同类别独立积累新表面。
  加权分数不是校准概率，也不能替代人工或模型核对。
- [ConceptGraphs, 93277a0](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/slam/utils.py)：
  检查 `compute_overlap_matrix` 的近邻表面重叠（分别计算非对称比例）。项目已经保存
  2.5 cm 表面体素和双向覆盖率，故继续使用现有精确交集及倒排索引，不重复引入 FAISS、
  不复制其在线增量融合。MaskClustering 不变。
- [Open3DIS, bc2a3b3](https://github.com/VinAIResearch/Open3DIS/tree/bc2a3b3ee7161f5754ad7a7fe77202e9a66adc8e)：
  查看深度一致性投影的实现，保留项目原有 MaskClustering / DepthQuality。

OpenMask3D 和 OVI-MAP 采用 MIT，保留完整上游许可证在
`cognitive_vln/pipeline/upstream_licenses/`。上述为适配，并非直接运行官方整套算法。

## 正式流程

1. Qwen 原有类别发现 → SAM3.1 只分割发现的类别 → DepthQuality 和 MaskClustering。
   发现、分割、融合设置没有改变。
2. 就每个几何实例计算类别提议：实际测量表面覆盖和深度支持率权重、边界裁剪惩罚，
   同类重复表面不多投票。缺少测量表面证据时保留既有原始票数。原始票数、类别分歧
   和独立观察位置继续记录并参与原有审查路由，不把加权胜出当作确认。
3. 用实际采集 RGB-D 做实例级可见性选择，候选来自原先选中的视角（包括该帧 Qwen
   没发现类别或未生成该实例 SAM 掩膜）。球体与视锥相交预筛，每帧深度仅加载一次；
   深度一致性验证排除遮挡，按可见测量体素比例、投影像素和边界裁剪排序。
   只有比已有观察更好，或对裁剪/类别冲突实例一样好时，最多增加一张全图上下文。
   不再调用 SAM，不拍摄新照片。青色点是投影证据，不是红色 SAM 掩膜，
   不得用于新增/修改几何、引用 observation 或移除掩膜。原实际审核证据全部保留。
   `instance_view_selection_audit.json` 报告扫描帧数、覆盖实例、成功补充与失败视角、耗时。
4. Qwen 固定候选类别，仍返回三个布尔/未知值（类别正确、掩膜正确、物理实例一致）；
   不允许复核时改类别。物理载体与图案/反射/背景区分更明确。
5. 已有跨类别冲突检查扩展到同类：仅双向实际表面重叠 >=65%，或目标表面全部包含
   且有实际共视，才调度比较；相距近或 AABB 重叠不能单独触发同类去重。
   Qwen 需明确判断同一物体、部件、不同物体、不确定。
   自动取消同类重复 ID 的严格条件：目标测量体素全集已包含在参考中、所有目标观察
   已展示、有真实同帧高清双方掩膜、两份类别正确、参考仍确认且后续没有移除观察或改类别。
   没有合并不同实例的测量几何；若存在独有表面或身份不清，保留证据供进一步核对。
6. 原选择性 GPT 路由保留。同类/跨类别冲突未解时才附加相应参考物体只读图片和位置。
   单一观察位置本身不触发 GPT；已安全解决的重复项不送 GPT。
   GPT 进行独立盲审：Qwen 的类别提议、检查结果、可疑 ref 标记、身份关系判断、
   送审原因均仅保留在内部日志，不传给 GPT。仍提供原始图片、深度几何和必要额外视角。
   不允许用参考物体的图片 ref 修改目标掩膜。

## 已验证与待验证

CPU 测试覆盖相机坐标往返、遮挡、4.49m 实际有效投影、不重复类别加权、
同帧不同类别不共享表面、原始几何与引用保持不变、投影文件校验失败、
缺失深度不生成证据、同类重复精确包含及视觉证明、不同实例不压制。

真实归档的 120 张及 80 张测试回放（已有融合测量表面，无新模型调用）：
130 + 184 = 314 个实例可计算表面权重，实际改变 3 个提议：
- 120 张：s00121 stool→chair（1 张 chair、3 张 stool，与旧 Qwen 后续审核 chair 一致）；
  s00137 chandelier→light fixture（需要重新视觉验证，弱分差不视为改善）。
- 80 张：s00079 ceiling light→light fixture（未重新模型审核）。
- 两套归档新冲突候选分别 16、25，均为跨类别；同类没有达到新的严格门槛。
  不能据此声称已经消除了最新完整图中的重复实例。

现有最新完整 27B 归档不含可重新读取的完整原始 RGB-D 深度，因此尚未运行真实
投影和 27B+SAM3.1 全流程；没有新增准确率/耗时结论。原始捕获保留在实验服务器时，
执行 [完整流程实验](object_e2e_experiment.md)；先通过项目规定的 Qwen 加速检查：
```bash
.model/bin/python -m cognitive_vln.qwen_acceleration
```
复用已验证的 Qwen/SAM 真实结果与原始捕获（`--reuse-inference`）可独立测试本次
新建图审核链路，不使用旧 `frozen_instances.json` 当作新视角证据。保持同组 120 张+远处/遮挡照片，
按官方物体 ID 一对一匹配评估物理身份、类别、位置与核心物体召回，另统计
不确定、重复、错误放行、GPT 送审量、输入 token 与投影/审核耗时；
真值只用于最终评价，不进入实际推理。
