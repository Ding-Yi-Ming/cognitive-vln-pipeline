# Unified GPT Mapping Agent：实施状态与验收

基线提交：`431d99b4b268df0ce03a86b154bf4ce7d610519d`。本页记录实际代码改动；上传的完整任务书另行保存，不以本文替代其完整验收要求。

## 统一流程

固定任务探索 → 每个任务局部检查 → 全局覆盖检查 → 区域与 Portal 空间理解 → 实例审核 → 知识缺口审计 → 原有冻结校验。共享状态是独立 sidecar，不替换 schema 7。几何通行、SAM 3.1、实例融合、Qwen 审核、原有导航执行器与动作预算仍由旧实现负责。GPT 只能提出语义意见和已知目标的观察需求，不能写入新几何边或伪造证据。

| 阶段 | 代码状态 |
| --- | --- |
| 0 基线 | 记录提交；真实基线测试未运行 |
| 1 相机与区域证据 | 独立真实 camera pose、grid cell 与安全几何锚点；严格模式可选 |
| 2 Portal | 多视角阈值像素/深度、双方相机位置、现有几何 crossing 验证；运动仍为 unknown |
| 3 共享知识状态 | 原子 snapshot、可回放 revision journal、证据约束的语义提案 |
| 4 兼容 Agent | 采集/审核/冻结入口及 GPT 请求审计；原有预算为权威，不增加动作 |
| 5 联合空间理解 | 联合请求、原有区域分区与独立 Portal 验证；区域修复后允许旧 Portal 审核回退 |
| 6 知识缺口 | 已实现确定性诊断与现有候选节点目录；主动观察执行/再建图闭环未实现 |
| 7 冻结回归 | 原有冻结 gate 保留；真实场景 17 和跨场景回归未完成 |

## 开关与测试

默认全部关闭，直到完成回归。兼容模式实验使用新的配置文件与输出目录，不覆盖历史冻结地图。可先只启用 `map_agent.enabled`，验证动作序列和预算等价；然后独立启用 `review.camera_pose_evidence`、`portal_review.verify_threshold_pixels`；最后启用 `map_agent.unified_region_portal`。阈值默认 0.35m。联合审核自动使用严格相机/Portal 验证。主动补图开关 `map_agent.knowledge_acquisition` 仍被拒绝，防止把诊断候选当作可执行运动命令。

```bash
.sim/bin/python -m pytest tests/test_camera_region_binding.py tests/test_portal_consistency.py tests/test_map_knowledge_state.py tests/test_map_agent_state_machine.py tests/test_spatial_understanding.py tests/test_knowledge_gap.py
```

验收需在用户的 Habitat/SAM/Qwen 环境中，用原始 scene 17 采集、区域审计包及历史冻结地图做对照；比较区域归属、Portal 错绑/漏绑、一级地标召回与准确率、拓扑连通、动作数、GPT 请求数、地图协议兼容性以及同一任务集 SR/SPL。缺失证据不能被当成已验证通过。当前不能声称这些指标已保持或改善。

## 审计产物

运行目录下的 `agent/` 包含 `knowledge_state.json`、`knowledge_state_events.jsonl`、`phase_transitions.jsonl`、`patches.jsonl`、`decisions.jsonl`、`knowledge_gaps.json` 和完成后的 `audit_summary.json`（按实际执行阶段生成）。区域与 Portal 审核另有各自审计文件。知识缺口的 candidate_nodes 只表示地图中已有可停靠候选，尚未验证当前机器人到达路径、实时障碍或观察效果；不得直接执行。当前兼容 Agent 不是经过端到端验收的主动建图系统。
