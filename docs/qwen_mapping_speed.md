# Qwen 建图速度：同输入 A100 对照

先测纯推理，不动识别和融合策略。80 视角 Qwen3.5-9B 实验（源提交 `5f37266`）的已记录耗时：类别发现 244.43s（84 请求、58,676 输入 token / 4,096 输出 token）；Qwen 实例审核 619.53s（Quality 臂 53 请求、578 张输入图、374,182 输入 token / 8,419 输出 token）；SAM 掩膜推理累计 21.18s；融合 2.34s。共享视觉墙钟 342.35s，不能将墙钟与其子阶段再累加。两个 Qwen 日志均报快速计算路径不可用而回退 torch。暂停前另有 baseline 的 18 次 GPT 已完成请求（242.77s），未应用于最后的 Qwen-only 地图。

最新版使用同一份归档质量投影证据做 CPU 回放：面积门槛后 369 掩膜/100 簇（旧 555/184），融合 2.46s，冻结审核证据 8.58s，25 个首轮 Qwen 审核批次共 353 张图片（含 45 张其余视角缩略图页）。这只是输入规模，不是新版 GPU 实耗或准确率。Qwen/GPT 新版审核必须实际重新推理。

## 先确认快内核：同一模型、完全相同请求

解压 `object-e2e-80-qwen9b-logs.zip`，令 `ARCHIVE` 指向包含 `qwen-discovery-requests.jsonl`、`quality/qwen-review-requests.jsonl`、`shared/detector_rgb`、`review-images` 的目录。

```bash
# CPU，校验原始图像哈希并统计全部旧日志（不加载模型）
.sim/bin/python -m scripts.benchmark_qwen_mapping_speed \
  --archive "$ARCHIVE" --output artifacts/speed/profile --profile-only
```

在原 A100 模型环境运行初步对照（每阶段固定均匀抽取 12 请求，包含较多图的审核请求）：

```bash
.model/bin/python -m scripts.benchmark_qwen_mapping_speed \
  --archive "$ARCHIVE" --weights models/Qwen3.5-9B \
  --limit 12 --expect-fast-kernels off --output artifacts/speed/torch
```

在独立、相同 torch/transformers/CUDA 基础环境中，按已安装 CUDA 及 torch ABI 安装匹配的 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention#installation) 与 [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)。避免直接覆盖正在使用的环境、升级基础 torch 而使对照混入其他变量。`FAST_PYTHON` 指向该环境的 Python。

```bash
"$FAST_PYTHON" -m scripts.benchmark_qwen_mapping_speed \
  --archive "$ARCHIVE" --weights models/Qwen3.5-9B \
  --limit 12 --expect-fast-kernels on --output artifacts/speed/fast \
  --compare artifacts/speed/torch/summary.json
```

每次在同一张独占 A100 上运行。脚本要求实际 fast path 状态符合指定条件，否则退出，不把 torch fallback 误当作加速。独立统计模型加载，预热后才计时，通过 CUDA 同步测量端到端单请求时长，报告输入/输出 token、GPU 峰值显存、输出是否有效、相同语义的请求数以及具体变化的请求 ID。脚本逐张核验归档图像 SHA-256；比较时拒绝不同模型权重、config、GPU 型号、dtype、torch/transformers 版本、提示词或图像。

若小样本稳定，去掉两臂的 `--limit`，另设输出目录，完整回放全部 84+53 个请求。比较的是类别集合和结构化审核结果，而非 JSON 格式；语义差异须打开原图检查，不能视作准确率测量。若发现明显漏检、错误拒绝或显存不稳定，不启用快内核配置。

快内核通过后，再使用 `docs/object_e2e_experiment.md` 的最新完整流程运行固定的 80 个视角，不使用旧 Qwen 审核结果替代新审核；分别统计真实墙钟、审核队列、融合配对及重要物体复核结果。先不要减照片、减 SAM 分割类别、减少 GPT 强制审核或恢复 3m 距离规则；这都会改变有效证据或质量，不属于这次纯性能对照。
