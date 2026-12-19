"""Select on validation only, then describe both test results with no post-test ranking."""
from pathlib import Path

from .common import dump, file_info, load, read
from .text import CHECKPOINTS
from .training import check_best


def select_pair(root, seed):
    base = Path(root) / f"seed_{seed}"
    selected = {}
    reference = None
    for name in CHECKPOINTS:
        path = base / name
        state = load(path / "best.pt")
        check_best(path, state)
        cfg = state["config"]
        if cfg["name"] != name or cfg["seed"] != seed:
            raise ValueError(f"Incorrect candidate: {path}")
        shared = {k: cfg[k] for k in ("train", "val", "schema", "settings", "code", "torch", "pyg")}
        for key in ("prepared_inputs", "validation_inputs"):
            shared[key] = {k: v for k, v in cfg[key].items() if k != f"{name}.pt"}
        if reference is not None and shared != reference:
            raise ValueError("Different settings or input graphs in the paired runs")
        reference = shared
        selected[name] = dict(epoch=state["epoch"], score=state["score"],
                              checkpoint=file_info(path / "best.pt"))
        del state
    dump(base / "selection.json", selected)


def fmt(x):
    return "N/A" if x is None else f"{x:.4f}"


def compare(root, output, seed):
    base = Path(root) / f"seed_{seed}"
    selected = read(base / "selection.json")
    rows = [f"# 静态地图分层编码器配对评测（种子 {seed}）", "",
            "两组各自按验证集选轮。以下是独立测试建筑的汇总指标。", "",
            "|模型|轮次|视图|物体准确率|物体 Macro-F1|坐标 MAE (m)|尺寸 MAE (m)|相对距离 MAE (m)|区域内容 micro-F1|",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    retrieval = ["|模型|视图|描述 Top1|原文本 Top1|描述 MRR|原文本 MRR|描述样本|",
                 "|---|---|---:|---:|---:|---:|---:|"]
    links = ["|模型|视图|连接 Top1|随机 Top1|连接 MRR|随机 MRR|候选数|有效/尝试|覆盖率|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in CHECKPOINTS:
        report = read(base / name / "evaluation_test.json")
        if (report["checkpoint"] != selected[name]["checkpoint"] or report["model"] != name
                or report["seed"] != seed or report["epoch"] != selected[name]["epoch"]
                or report["split"] != "test" or report["masked"]["folds"] != 5):
            raise ValueError(f"Wrong evaluation for {name}")
        for view in ("clean", "masked"):
            p = report[view]["pooled"]
            obj, desc, link = p["object_category"], p["description"], p["recorded_links"]
            values = [obj["accuracy"], obj["macro_f1"], p["coords_mae_m"], p["size_mae_m"],
                      p["relative_distance_mae_m"], p["region_contents"]["micro_f1"]]
            rows.append(f"|{name}|{report['epoch']}|{view}|" + "|".join(map(fmt, values)) + "|")
            values = [desc[k] for k in ("top1", "raw_text_top1", "mrr", "raw_text_mrr")]
            retrieval.append(f"|{name}|{view}|" + "|".join(map(fmt, values)) + f"|{desc['n']}|")
            values = [link[k] for k in ("top1", "random_top1", "mrr", "random_mrr")]
            links.append(f"|{name}|{view}|" + "|".join(map(fmt, values)) +
                         f"|{link['candidates']}|{link['n']}/{link['attempted']}|{fmt(link['coverage'])}|")
    rows.extend(["", *retrieval, "", *links, "",
                 "完整输入衡量已记录信息的保留，遮蔽输入衡量缺失信息的恢复。"
                 "原文本基线始终读取完整文本。语义余弦仅供各模型内部诊断。",
                 "", "负例仅表示转换图未记录该关系。候选检索无法推断实际通行性或导航成功率。"
                 "单个种子只支持初步诊断。逐建筑、各类别和各字段统计见 evaluation_test.json。"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
