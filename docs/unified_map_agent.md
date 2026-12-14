# Task-Integrated GPT Mapping Agent

基于最新任务书 3.0。新采集协议 task_integrated_semantic_then_global_v3；最终地图保持 Schema 7。旧实现归 Git 历史，重构前基线 35d6b88c02cf252bf6a6652abc78731eaf8f18ca。请使用新输出目录，不混用旧 capture。

## 运行结构

- MappingRun 持有单一 MapAgent 与 MapKnowledgeState；固定任务不换序。程序执行安全导航，事件触发 JointMappingDecision，任务结束直接开始下一任务；全部任务结束仅一次全局覆盖。
- 联合决策包括导航、场景、实例关联、空间关系、Portal、地图提议、感知/观察请求及任务进度。候选 ID 和真实证据引用需通过验证；GPT 不得写几何或确认实例身份。
- 在线感知复用现有 SAM 3.1、RGB-D 反投影、World、MaskClustering 与独立标注审核入口。在线实例是候选，不直接等同最终实例。保留最终成熟批量融合与审核作为一致性验证。
- Region/Portal 在线候选经最终联合空间理解核验，摄像机位置、深度、像素、几何连接和真实运动保持独立证据。观察请求目前仅支持安全 survey/scan，真实结果不自动关闭语义缺口。
- 最终冻结和评测入口检查新协议及 Schema 7 原安全约束。

## 实施与验收状态

| 功能 | 状态 |
| --- | --- |
| 单 Agent / State / 固定任务 | 已接入 |
| 删除逐任务局部补图，保留一次全局覆盖 | 已修改控制流；仍使用内部 POST_TASK 标签表示最终全局段 |
| 联合决策、事件认知、预算 | 已接入；初始阈值尚未实测标定 |
| SAM、MaskClustering、独立审核任务内调度 | 已接入；未完成真实模型回归 |
| Region、Portal、关系的任务内认知 | 候选；最终空间验证保留 |
| 主动知识缺口闭环 | 原地观察请求及结果审计；安全远距复访和自动缺口关闭未完成 |
| 在线实例身份持久化与最终图一致性 | 未完成完整验证；在线候选与最终重建分开 |
| 全量 pytest、Habitat、Scene 17 与 SR/SPL 回归 | 未验收 |

默认联合决策上限每任务 12、全局总 120；观察请求每任务 3，SAM 5、独立审核 3。初始触发间隔 2m/30s/45°，需要实测调整，不能解释为性能保证。

## 测试

```bash
.sim/bin/python -m compileall -q cognitive_vln
.sim/bin/python -m pytest --collect-only -q
.sim/bin/python -m pytest -q
.sim/bin/python -m cognitive_vln.cli map --output artifacts/task-integrated-new
````

真实回归须提供原始 capture、Scene 17 审核包和历史冻结地图，并比较任务 SR/SPL、地图区域/入口、核心实例召回与准确率、模型调用数、时延、内存和移动开销。不得将提交测试代码等同通过真实测试。
