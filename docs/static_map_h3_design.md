# H3 离线静态编码

```text
VisibleView → 字段融合 → Local × 2 → 区域查询和物体求和
   → Region / Portal × 2 → 每区域摘要均值
   → 基础区域 + 未归属摘要 → GlobalPool → G (D)
   → 区域条件门控 → 可见下行边 → LocalRefine → Z (D)
                           区域摘要投影 → R (D) → 均值回填 Z 的区域行
```

保留现有 [PyG TransformerConv](https://pytorch-geometric.readthedocs.io/en/2.7.0/_modules/torch_geometric/nn/conv/transformer_conv.html) 稀疏局部和拓扑更新。每区域查询数按可见上行引用数除以 8 向上取整，限制在 1 至 4。多重归属全部保留。两个端点各自归属于唯一且不同的基础区域时阻断局部直连。门口可参与局部锚点和高层消息。区域每个查询先读局部引用再叠加拓扑上下文。

全局读出借鉴 [Set Transformer 的 PMA](https://proceedings.mlr.press/v97/lee19d.html) 和[作者实现](https://github.com/juho-lee/set_transformer/blob/master/modules.py)。这里用 PyTorch 多头注意力和前置归一化实现共享查询，按任务书增加 FP32 求和及 signed-log 分支、区域去重成员求和、独立输出投影和偏置初始为 −2 的门控残差。单槽直接广播，多槽按区域查询读取。未归属摘要加入独立类型参数。每栋独立前向，batch 接受视图列表。

隐藏宽度 H 与记忆宽度 D 可分开设置。所有探针读取最终 D 维输出。Global 无坐标、实体 ID 或物理边。反馈以 G 为唯一全局来源，增量同时更新区域描述和该区域所有摘要。最后一层仅更新非区域行。门控、槽相似度及求和范数仅在诊断日志中保存。

权重格式为 static-map-local-region-global-1，记忆格式为 static-map-memory-h3-v1。独立编码器严格加载全部编码参数。decoder_only.pt 保存重建头，另训的融合探针保存在对应评测结果旁。导出每个分割的首图复读比对 Z/R/G。CPU 测试用 1e-5 容差，GPU BF16 独立复读允许绝对和相对容差各 0.01。在线读取与导航决策仍未实现。

导出与独立复读在确定性算法上下文中运行，避免 CUDA 稀疏归约的顺序波动经 BF16 放大。进程结束该调用后恢复原有设置。建议在独立进程中执行，已初始化 CUDA 的调用方应在进程启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。该上下文涉及进程级设置，勿与训练线程并发切换。训练及选轮沿用原数值协议。
