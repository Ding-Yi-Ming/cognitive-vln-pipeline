# SAM3.1 远距离观测专项实验

## 历史回查（2026-12-06）

- [5b5fbc536](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/5b5fbc536d3324192ceac3a65f5d4d361c6260c3) 于北京时间 12 月 5 日 12:46 加入 3m：对 SAM 已输出的掩膜测量原始 RGB-D 像素的实际相机射线距离（不是光轴 Z），拒绝中位距离超过 3m 的掩膜，不裁剪 RGB，不改变 SAM 推理。目标是阻止不可靠远景证据污染物品地图，而不是提高 SAM 本身的分割准确率。
- [28c2d877f](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/28c2d877f38cb80effdebeef295b9d6fd41fd7c8) 于当天 13:12 将整张掩膜中位距离门槛改为逐像素近距离保留：大物体可能跨越 3m，远处表面不能用于定位。
- [e3e73ba2e](https://github.com/Ding-Yi-Ming/cognitive-vln-pipeline/commit/e3e73ba2e235e50bfb34fdab5d46638d49d481d4) 于当天 14:02 增加连续大物体近表面救回、反射记录及实例融合修复。此前更早的两个地图人工记录见 [sam_core_risk_audit.md](sam_core_risk_audit.md)，类别错、镜子/吊灯/沙发碎片等均真实存在，但没有按距离统计错误率。

实际旧档案：

| 运行 | 距离门槛前（去重后） | 接受 | 全在3m外 | 近表面或深度支持不足 | 接受但有远侧像素 |
|---|---:|---:|---:|---:|---:|
| 纯 SAM 3f1d59e | 12376 | 6159 | 4202 | 2015 | 3718 |
| 48视角混合 SAM 0ce4a20 | 514 | 431 | 79 | 4 | 26 |
| 9B 完整建图分析包 | 29796 | 18740 | 8099 | 2957（含1无深度） | 8798 |

来源：旧纯 SAM 的 map/comparison.json.sam31_range_filter，混合/9B 包的 sam31_range_audit.json。后三种计数不能算独立对象或者错误率；被过滤者不一定是错的，不同流程不是同一控制实验。

对 3f1d59e 纯 SAM 的已保留观察，匹配后来分析包中相机参数完全一致的原场景 WebP，共 4612 条掩膜（不是旧推理的逐字节 RGB）。其中中位掩膜距离 >3m 的 372 条为跨边界幸存样本；按距离两组和 bbox 短边是否小于图像边长 7.5% 区分四组，固定随机种子 20261206、每组 8 张不重复 frame:view 的图进行视觉抽查。例子：

- f00094:left：3.17m 弧形沙发整体基本正确，63% 有效掩膜像素在 3m 外；按3m裁掉远端会损失大部分表面。
- f00209:left：3.28m 吧台台面轮廓基本正确，约66%有效像素在3m外。
- f00707:front：3.04m 床头柜被叫为 desk，轮廓大致落在床头柜；标签错与几何定位错需分开。
- f00025:right：3.12m desk 只见边缘少量不连续区域，不能肯定独立物品。
- f00151:right：2.96m 吊灯单个发光部分被当作 lamp 的掩膜；近距离也有部件碎片问题。
- f00139:right：1.50m television 的不完整、带扫描破损背景的轮廓依然难得到完整物品。

这里只是幸存掩膜的定性证据；32 张存在同一实物多次出现，实际抽到的远组范围约 3.01–3.28m，无法评估完整被剔除的 >3m 掩膜，更不能宣称目前 Qwen 引导的 SAM3.1 远景精度已改善。此分析环境无原始逐帧深度或 GPU 模型权重，尚未完成新模型受控复测。

## 专项测试：先看实际问题，再决定门槛

保持 [80视角实验](object_e2e_experiment.md) 不变，新增
`configs/experiments/17DRP5sb8fy_objects_100views_far.json`，
附加 20 个实际已采集的不同位姿。检查原 RGB 和相机投影后选取：
西侧沙发 6，床 6，东侧沙发 3，走廊开关区域/遮挡对照 5。
约 3–8m 的目标中心距离仅用于选样，既不是掩膜深度也不保证中心可见；
特别是走廊小物体和隔墙目标，人工标注时不得将不可见对象算成漏检。

在原 A100 机器运行（需要同一 capture 和 map，不能拿导出后被裁过的 mask 替代原始推理）：

```bash
CAP=artifacts/scene1-continuation-20261205/capture
MAP=artifacts/scene1-latest-3f1d59e/map/map.json
OUT=artifacts/object-e2e-100-far-qwen27b
ARGS=(--capture "$CAP" --map "$MAP" --refs configs/experiments/17DRP5sb8fy_objects_100views_far.json --output "$OUT" --model Qwen3.8-27B)
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${ARGS[@]}" --stage prepare
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${ARGS[@]}" --stage inference
# CPU: 读取同一次冻结的视觉输出、原始 RGB 和原始深度；无需重新加载模型。
.sim/bin/python -m cognitive_vln.v3.object_far_audit --capture "$CAP" --output "$OUT"
# 完成 baseline / quality / scene 三臂，直接复用本实验推理及图像。
.sim/bin/python -u -m cognitive_vln.v3.object_experiment "${ARGS[@]}" --stage full
```

如果原 80 视角已经运行完整，不必重跑 80：可以先在其 OUT 上执行 object_far_audit；另建输出只用新增20个 ID 做远景诊断。100视角版本则用于需要所有近远视角共同参与全局融合的完整对照。不要修改已有 OUT 的 manifest。

far-audit/measurements.json：逐个去重后、距离过滤前的真实提议，记录原始 RGB 像素面积、短边与相对尺寸、有效深度比例、0.1/0.5/0.9 距离分位数、>3m 像素比例和未校准 SAM mask score。
按 0–3、3–5、>5m 及 648 等效短边 24、64 像素分层（仅用于统计，不作为验收门槛）；默认每层最多抽12个。sample.json 固定样本，panels 提供实际原图红轮廓和局部裁剪，裁剪放大用于人工看图而非增加模型信息。审核人员看图后独立填写：

- category: correct / incorrect / unclear，评估 SAM prompt 对物理对象是否正确。
- region: whole_visible / valid_partial / mixed_or_wrong / not_physical / unclear。有效局部表面不必整物轮廓；画中内容、镜中虚像、背景等不是新增物品。多个实体混入或严重污染也不是可用掩膜。
- physical_id：可选人工物理实例 ID，note 解释困难。不确定态保持未知，不能算正确。
- 如要量化漏检，使用原实验 truth.json，完整标注选定视角里的可见物体以及该视角**所有** mask 的归属或 null（不可判断的 mask 留空即不统计该视角的召回）；可新增 `view_object_range_m: {ref: {physical_id: 正距离米数}}`，由物体实际可见表面上的原始深度和相机射线独立测量，不可用预测掩膜距离代替。未测距离归到 unknown。真实不可见物体不列入 view_objects。

```bash
cp "$OUT/far-audit/review-template.json" "$OUT/far-audit/review.json"
# 完成独立审核，按需填 truth.json，然后：
.sim/bin/python -m cognitive_vln.v3.object_far_audit --capture "$CAP" --output "$OUT" --review "$OUT/far-audit/review.json" --truth "$OUT/truth.json"
```

summary.json 显示每层提议总数、已审核有效局部比例/标签正确比例、三个几何臂接纳的错误标签/错误区域与丢失的可用观察，可选真值分别统计 Qwen 未发现类别、SAM 在类别已发现条件下仍未分割出的独立物体。未知不得被计为正确，也不能将未出掩膜的对象从召回分母消去。结合原实验 evaluation.json 统计实例误并、漏并、占地/中心误差和最终审核后的结果。

## 结果之后才决定正式策略

若远景大轮廓正确：让其提供跨视角完整范围，但深度/遮挡仍必须一致。远景轮廓错、类别错或太小：保留候选，优先同一实际空间中看得清的另一真实视角验证；禁止将未验证孤立远景候选直接作为正式地标或融合桥梁。若同一相机真实高清 RGB 有细节，可对少数疑难区域做原图裁剪后重跑 SAM3.1（用全图 Qwen 上下文避免语义脱离，映射轮廓回原深度坐标）。数字放大不创造真实细节。仍无可辨可靠证据的对象应待审，必要时补拍，而不是强行输出标签。区分 Qwen 漏报类别、SAM 区域错误、深度污染和跨视角错误融合；优先修复当前实验中实测占主导的问题。不在本次专项中调整生产 3m 默认值或增加所有帧的重复推理。
