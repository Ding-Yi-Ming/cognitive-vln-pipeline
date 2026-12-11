# 研究项目共享规则

在 Research 的 `projects/` 下使用本仓库时，先读取并遵循 [Research/AGENTS.md](../../AGENTS.md)。其中定义了实验归档和长时间实验的终态回执。

# Git

每完成一项涉及仓库变更的任务，在验证结果后创建一次 Git 提交。提交范围限于该任务的变更。

# 文件内容校验

新增实现不得引入 SHA-256 等全文件内容校验。模型启动时用文件属性记录权重版本。

# GPT 建图与审核

按指令导航和实例 GPT 审核默认使用 GPT-6.1 Terra。区域划分、区域边界与归属判断默认使用 GPT-6.2 Sol。任务途中需要补采观测、几何修复或处理建图循环时，以及各任务的局部补图和最后的全局补图，也使用 GPT-6.2 Sol。独立的 Codex 审核会话使用 `medium` 推理级别，并按各请求的 `codex_reviewer` 参数启动。

# 离线 Qwen 建图推理

Qwen 的物体发现与实例审核必须启用 CUDA BF16、FlashAttention-2、Flash Linear Attention、causal-conv1d 和生成 KV cache。启动时必须验证真实模型的加速路径，不得静默降级；缺少 CUDA 内核或依赖时先修复模型环境。运行前用 `.model/bin/python -m cognitive_vln.qwen_acceleration` 检查 CUDA 内核，日志保留实际后端及推理耗时。不要通过缩小输入图像、减少观察证据、量化权重或改变审核策略冒充推理加速；复用缓存不算实际推理测速。本要求针对离线建图的 Qwen 生成，不改变端侧导航决策。
