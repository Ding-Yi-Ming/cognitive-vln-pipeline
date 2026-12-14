# Task-Integrated GPT Mapping Agent — V4 repair implementation

本轮直接修改 main，基线为 2b3833fbbfe620f3c8b8126cff5083eb139a741d。新运行使用独立输出目录；工作状态 schema 6，最终地图仍为 Schema 7。

## 主流程

固定任务 → 原有安全运动和传感器采集 → 事件触发联合 GPT 认知 → 工作语义记录、按需 SAM/MaskClustering/实例审核 → 任务内知识缺口观察 → 下一任务 → 最后一次全局覆盖 → 完整 canonical 实例融合 → 在线语义优先的确定性空间收敛 → 剩余实例与区域归属审核 → 冻结。

- CandidateResolver：Region 使用程序分配的稳定 UUID；GPT 区分 camera_inside_candidate 和 visible_only，语义状态与几何状态分开。保存 Portal、关系和实体关联记录，保留真实证据指纹。
- online_spatial：将已评估在线 Region 转为原有 geodesic partition 输入，保留稳定 ID；在线 Portal 复用阈值像素，继续原 RGB-D 和 crossing 检查。没有任何有效种子的物理 scope 才执行 targeted review。已有在线语义的 scope 若发生明确冲突则阻塞并输出具体问题，尚未自动解决全部复杂冲突。
- 任务内观察允许原地 survey 和有 pending gap 的已连通候选视点，初始 detour 上限 4m；实际新证据回写，不把运动完成当作语义问题解决。
- 实例 lineage 以精确 frame/polygon 指纹记录在线版本到最终实体；部分重叠保持待核实。
- TokenLedger 记录请求、SHA256、分辨率、实际 API usage、缓存命中、阶段和重复图片；缺失 usage 单独计数。图片在单请求内去重，不盲目删除不同用途图像。
- 删除旧 post_task_exploration.enabled 配置。内部 POST_TASK 日志标签仅用于最后一次全局覆盖，保留既有 trace 消费者。
- 保留原 SAM 3.1、240 类词表、MaskClustering、独立 Qwen/GPT 实例审核、物理安全、楼梯和 point-landmark 处理。

## 当前限制与验收

完整在线/离线 SAM cache 复用尚未解决（现有在线与离线类别集、图像渲染路径不同）；最终独立标注仍走成熟完整流程，不假设 provisional 与 canonical 完全等价；复杂区域/Portal 冲突仍需 targeted repair；实际全量 pytest、Habitat、Scene 17、SR/SPL 和 Token 降幅需要真实实验。

## 输出文件

- agent/knowledge_state.json 与 journal
- agent/token_ledger.jsonl、agent/token_audit.json
- map/spatial_understanding/online-spatial-audit.json、region_lineage.json、region_evidence_audit.json、portal_consistency_audit.json
- map/instance_lineage.json
- map/map.json、map/freeze_manifest.json

## 测试

```bash
.sim/bin/python -m compileall -q cognitive_vln
.sim/bin/python -m pytest -q
.sim/bin/python -m cognitive_vln.cli map --output artifacts/task-integrated-repair-v4
```

必须用真实历史地图比较核心实例召回、正确率、区域归属、Portal、SR/SPL、模型调用量与实际 Token；提交测试代码不等同真实场景通过。
