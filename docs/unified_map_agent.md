# Unified GPT Mapping Agent — Clean Architecture 实施记录

依据 2026-12-14 正式重构任务书 2.0。旧代码归档在 `archive/pre-unified-map-agent-2026-12-14`，基线 `55f73583be2e4e3f4d40b20d4f07736aa6fa0737`。开发直接在 main 进行；旧 Agent 不作为正式建图的隐式后端。

## 当前代码路径

- CLI `map` / `rebuild-map` → MappingRun（统一 Agent 上下文）。
- `mapping/agent_prompts.py`、`map_agent_models.py`、`map_agent_tools.py`：正式操作 schema、候选 ID 与原有安全执行器。
- `mapping/manual.py`：仍包含固定任务、局部和全局采集调度；GPT 决策统一通过 MapAgent，不再调用旧 mapping_decision。
- `semantic/evidence_registry.py`、`camera_region_binding.py`：独立相机 pose、来源、文件校验、camera cell 和稀疏 anchor。
- `semantic/spatial_understanding.py`：正式联合 Region/Portal 请求与显式修复；Portal 坐标来自测量。
- `semantic/map_knowledge_state.py`：版本、快照、事件日志、工具来源权限和语义提案。
- `semantic/map_export.py`：原有地图冻结校验、冻结状态载荷及可重复导出。

## 任务书验收状态

| Phase | 实施情况 |
| --- | --- |
| 0 | Git 归档分支；场景及历史性能基线未重跑 |
| 1 | Camera/Portal 修复及测试代码；Scene 17 未回归 |
| 2 | 状态事件、权限、快照、重放、冻结载荷；所有工具仅通过 StateStore 更新尚未完成 |
| 3 | 统一结构化 AgentAction、候选校验及审计；并非全部操作已有可用工具 |
| 4 | CLI 共享生命周期；采集循环尚未完全拆分成 Agent 调度 |
| 5 | 正式建图联合空间理解，无隐式旧 Portal fallback |
| 6 | 保留成熟检测、融合、审核及缓存；仅阶段级工具调度，实时增量调度待实现 |
| 7 | 缺口诊断和安全候选路径规划；未接通真实复访及增量检测/融合闭环 |
| 8 | Schema 7 冻结 manifest 和 README；未通过全量测试、真实建图和 Scene 17 验收 |

## 测试

```bash
.sim/bin/python -m compileall -q cognitive_vln
.sim/bin/python -m pytest --collect-only -q
.sim/bin/python -m pytest -q
```

定向测试包含相机证据、Portal、MapKnowledgeState、MapAgent、联合空间理解和缺口诊断。移除了已经废弃的大物体联合审核模块的过时测试依赖，不以删除现行算法测试规避失败。不能将提交测试代码视为已运行通过。

真实回归需使用 scene1-region-audit-17DRP5sb8fy.zip、原始 capture 及历史冻结地图；对照 495 格共同可走区域、302 格旧错分、相机/seed、Portal 验证、实例质量、固定任务及预算、SR/SPL。当前阈值 8 px、0.20m、0.35m 是开发初值，需要真实数据标定。

## 产物

agent/ 下记录知识状态快照、事件 journal、phase transitions、patches、decisions、knowledge gaps。正式 map/ 下记录 map.json 和 freeze_manifest.json。未知及未验证状态不能升级为 confirmed。当前代码为开发中，不是任务书 Definition of Done。
