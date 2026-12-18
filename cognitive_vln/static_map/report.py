"""Compare paired, held-out results only after both checkpoint selections are locked."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from .common import dump, read
from .experiment import destination
from .model import ABLATIONS
from .text import CHECKPOINTS


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("different maps")
    delta = torch.tensor([a[k]["score"] - b[k]["score"] for k in a], dtype=torch.float64)
    idx = torch.randint(len(a), (10000, len(a)), generator=torch.Generator().manual_seed(173))
    sample = delta[idx].mean(1)
    return dict(mean=float(delta.mean()), wins=int((delta > 0).sum()), maps=len(a),
                lower=float(sample.quantile(.025)), upper=float(sample.quantile(.975)))


def report(root):
    audit = read(root / "audit.json")
    expected = {k: v["nodes"] for k, v in audit["maps"].items()}
    results, configs, selected, clean, ablations = {}, [], {}, {}, {}
    for name in CHECKPOINTS:
        out = destination(root, name)
        config = read(out / "config.json")
        configs.append({k: v for k, v in config.items() if k not in ("text", "trainable")})
        export = read(out / "export.json")
        if export["counts"] != expected:
            raise ValueError("export incomplete")
        clean[name] = export["unmasked_test_semantic"]
        history = read(out / "history.json")
        if len(history) != config["epochs"] or history[-1]["steps"] != len(config["train"]) * len(history):
            raise ValueError("training budget mismatch")
        best = max(history, key=lambda r: r["score"])
        selected[name] = dict(epoch=best["epoch"], score=best["score"],
                              initial=read(out / "initial_validation.json")["metrics"]["score"],
                              encoder=str((out / "encoder_only.pt").resolve()))
        test = read(out / "test.json")
        if set(test["full"]["maps"]) != set(audit["splits"]["test"]):
            raise ValueError("test split mismatch")
        results[name] = test
        ablations[name] = {mode: paired(test["full"]["maps"], test[mode]["maps"])
                           for mode in ABLATIONS[1:]}
    if configs[0] != configs[1]:
        raise ValueError("unpaired settings")
    a, b = [x["full"] for x in results.values()]
    for key in ("classes", "relations"):
        if a[key] != b[key]:
            raise ValueError(f"unpaired {key}")
    for k in ("semantic", "validity", "edge", "category", "geometry"):
        field = "n" if k != "geometry" else "counts"
        if a["metrics"][k][field] != b["metrics"][k][field]:
            raise ValueError(f"different metric populations {k}")
    comparison = paired(a["maps"], b["maps"])
    winner = max(selected, key=lambda k: selected[k]["score"])
    delta = a["metrics"]["score"] - b["metrics"]["score"]
    dump(root / "comparison.json", dict(selected=selected, recommended=winner,
         test_pooled_delta_neo_minus_edge=delta, test_building_delta_neo_minus_edge=comparison,
         full_minus_ablation=ablations, unmasked=clean,
         test={name: v["full"]["metrics"] for name, v in results.items()}))
    lines = ["# 完整静态地图编码器对照", "",
             f"按验证集预设综合分选择 **{winner}**。测试集汇总分差（NeoBERT 减 EdgeCoder）为 {delta:+.4f}。",
             f"按建筑等权，NeoBERT 在 {comparison['wins']}/{comparison['maps']} 栋上领先，"
             f"平均分差 {comparison['mean']:+.4f}，配对重采样 95% 区间 "
             f"[{comparison['lower']:+.4f}, {comparison['upper']:+.4f}]。",
             "区间只反映建筑抽样波动。单次配对种子无法量化训练随机性。",
             "", f"完整图共 {audit['total_nodes']:,} 个节点，{audit['total_edges']:,} 条关系。"
             "61 栋训练，11 栋验证，18 栋测试。未使用导航任务或轨迹。",
             "", "## 验证集与完整导出", "",
             "|模型|初始验证分|最优轮|最优验证分|完整图描述 Top-1|完整图 MRR|跨图同异类余弦差|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in selected.items():
        u = clean[name]
        lines.append(f"|{name}|{v['initial']:.4f}|{v['epoch']}|{v['score']:.4f}|"
                     f"{u['top1']:.4f}|{u['mrr']:.4f}|{u['gap']:.4f}|")
    lines += ["", "## 独立测试地图上的遮蔽恢复", "",
              "|模型|条件|综合分|坐标 MAE (m)|尺寸 MAE (m)|相对距离 MAE (m)|类别准确率|类别宏 F1|"
              "关系准确率|关系宏 F1|有效性 P|有效性 R|有效性 F1|描述 Top-1|描述 MRR|同异类余弦差|",
              "|---|---|" + "---:|" * 14]
    for name, result in results.items():
        for mode in ABLATIONS:
            m = result[mode]["metrics"]
            g, c, e, v, s = [m[k] for k in ("geometry", "category", "edge", "validity", "semantic")]
            numbers = [m["score"], g["coords_mae_m"], g["size_mae_m"], g["dist_mae_m"],
                       c["accuracy"], c["macro_f1"], e["accuracy"], e["macro_f1"],
                       v["precision"], v["recall"], v["f1"], s["top1"], s["mrr"], s["gap"]]
            lines.append(f"|{name}|{mode}|" + "|".join(f"{x:.4f}" for x in numbers) + "|")
    lines += ["", f"共评测 {c['n']} 个有类别的节点，其中训练词表外 {c['oov']} 个按错误计。"
              f"独立描述检索覆盖 {s['n']} 个物体，每次在 {s['candidates']} 个候选描述中排序。",
              "综合分等权汇总训练尺度归一的几何得分、类别宏 F1、关系宏 F1 和描述 MRR。"
              "教师重建损失不参与排名。跨图余弦差为不同建筑中同类对和异类对的平均余弦相似度之差。",
              "", "## 推理时消融", "", "正数表示完整模型的建筑平均综合分更高。", "",
              "|模型|移除或扰动|分差|配对重采样 95% 区间|", "|---|---|---:|---:|"]
    for name, items in ablations.items():
        for mode, diff in items.items():
            lines.append(f"|{name}|{mode}|{diff['mean']:+.4f}|"
                         f"[{diff['lower']:+.4f}, {diff['upper']:+.4f}]|")
    lines += ["", "no_gnn 关闭消息传递，shuffle 置乱关系记录，rewire 打乱边起点，"
              "no_self 隐去被测节点自身输入，no_text 移除地图文本通道。未为消融重新训练。"]
    (root / "comparison.md").write_text("\n".join(lines) + "\n")


def archive(root, path):
    """Small offline review bundle with processed maps and reproducibility records."""
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for filename in ("comparison.md", "comparison.json", "audit.json", "schema.json",
                         "descriptions.json", "text_index.pt", "neobert.pt", "edgecoder.pt"):
            bundle.write(root / filename, filename)
        for item in sorted((root / "graphs").glob("*.pt")) + sorted((root / "outputs").glob("*/*.json")):
            bundle.write(item, item.relative_to(root))
        for item in [Path("docs/static_map.md"), Path("requirements-static-map.txt"),
                     Path("scripts/train_static_map.sh"), *Path("cognitive_vln/static_map").glob("*.py")]:
            bundle.write(item, item)
