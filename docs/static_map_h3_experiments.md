# H3 实验与复现

在冻结的源码树中设置 PREPARED、OUT、PYTHON、STATIC_MAP_REVISION 和 DEVICE。用 tmux 执行脚本。若尚无 neobert.strict.pt，先用锁定版本的本地 NeoBERT 重算。

```bash
"$PYTHON" -m cognitive_vln.static_map cache-text --prepared "$PREPARED" --models models --strict-only neobert --device "$DEVICE"
bash scripts/run_static_map_h3.sh
```

脚本按顺序做单测、validate-data、prepare-targets、make-candidates 和协议冻结，再逐模型 train、evaluate、export，最后 summarize-h3。输出布局为 OUT/E4/seed_173/neobert。可单独运行同一 CLI，train 的 --out 指向实验名目录，--cache-root 指向共用 OUT。--resume 仅接受相同数据、协议、代码、配置及完整轮次状态。实验中断后保留原始工作树与状态文件，复核失败原因再续跑。外部回执需在启动时绑定原对话。

| 对照 | 唯一设置或用途 |
|---|---|
| E0 | 历史提交 7a84fc4 及当时配置独立复现，当前配置为历史索引，旧分数不进入 H3 表 |
| E1 | 无全局，区域求和与一层局部细化 |
| E2 | 均值加求和，增加全局监督 |
| E3 | 共享查询加求和，仅全局读出 |
| E4 | E3 加门控回传 |
| E5 | E4 关闭最终局部细化 |

首轮 NeoBERT 依次 E1、E3、E4、E2、E5，种子 173。E1/E3/E4 再做 271、389。EdgeCoder 单独复核 E1/E4。A1 关闭专属损失，A2 增加槽，A3 与 A7 共用无全局四层区域模型，A4 关闭物体求和，A5 两个配置均在训练和验证删除派生摘要。large_512 单改宽度，wide_deep 和 wide_compact 比较四层局部及四层区域下 D=512/256。后续消融与扩容根据首轮验证结果单独安排。独立去摘要实验另设输出根并指定原 --cache-root，分开汇总。

结构组统一 H=D=256，AdamW 每图一步、24 轮、学习率 0.0003、5% 预热后余弦衰减、梯度裁剪 1。两视图分开反传，权重 1 和 0.5，新增任务仅监督完整图。保留原局部类型平衡，存在与计数各按有效正负分组平均。内容头监督直接成员，统计头只监督基础区域数。训练诊断每轮固定前三栋，选轮后评全部训练图。融合距离头在冻结特征上单独训练。统计基线仅用训练集均值、类别频率和按物体总数缩放的频率。独立物体 MLP、区域文本、区域对几何探针仅作输入对照。

评分版本 static-map-evaluation-h3-v1。BF16 编码，最终相似度及连接打分使用 FP32 并关闭 TF32。唯一最高正例为严格命中，并列期望取最高集合正例占比。平均并列名次为更高项数加 (并列数+1)/2，取倒数报告 MRR。近并列阈值 1e-6 单列。几何主指标为 x/z 水平欧氏误差均值。

冻结同种子 E1 最佳验证轮。候选完整物体 Macro-F1 和遮蔽 hard_same_region MRR 降幅分别不得超过 0.01，水平误差增幅不得超过 5% 或 0.001 米中较大者。共同分数为 0.35 × 区域存在 Macro-F1 + 0.20 × exp(−区域 log1p 计数 MAE) + 0.45 × 仅区域对 Macro-F1。平分选早轮。无合格轮时 best_common.pt 标记 not_qualified，仅作诊断。best_local 和 best_global 不参与主评测。测试仅在预算完成且选轮复核后执行，严禁根据测试结果调参。

## 第二阶段

另设空的 OUT 和 STATUS，将 H3_REFERENCE_RUNS 指向完整首轮输出根，保持 PREPARED 与首轮一致，执行同一个 scripts/run_static_map_h3.sh。第二阶段只读首轮的候选、目标和 E1 选轮记录。10 组均使用 NeoBERT、种子 173 和相同的 24 轮预算。A3 和 A7 的模型与配置完全相同，合并为 A3_A7 一次训练。A1 不报告未接受训练的 Global 专属头。A5_E1 与 A5_E4 在训练、验证、测试中统一改用去摘要视图，仅在 strict 子目录内互相比较。资格标签继续参照首轮同种子 E1，专门体现原始保真门槛。其余配置在主目录汇总。第二阶段为预先定义的单种子消融，首轮报告及资格不随其结果变化。
