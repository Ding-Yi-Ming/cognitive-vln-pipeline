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
        state = load(path / "best_common.pt")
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
        selected[name] = dict(
            epoch=state["epoch"], score=state["score"], checkpoint=file_info(path / "best_common.pt")
        )
        del state
    dump(base / "selection.json", selected)


def fmt(x):
    return "N/A" if x is None else f"{x:.4f}"


def compare(root, output, seed):
    base = Path(root) / f"seed_{seed}"
    selected = read(base / "selection.json")
    rows = [
        f"# 静态地图分层编码器配对评测（种子 {seed}）",
        "",
        "两组各自按验证集选轮。以下是独立测试建筑的汇总指标。",
        "",
        "|模型|轮次|视图|物体准确率|物体 Macro-F1|坐标 MAE (m)|尺寸 MAE (m)|相对距离 MAE (m)|区域内容 micro-F1|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    retrieval = [
        "|模型|视图|描述 Top1|原文本 Top1|描述 MRR|原文本 MRR|描述样本|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    links = [
        "|模型|视图|连接 Top1|随机 Top1|连接 MRR|随机 MRR|候选数|有效/尝试|覆盖率|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CHECKPOINTS:
        report = read(base / name / "evaluation_test.json")
        if (
            report["checkpoint"] != selected[name]["checkpoint"]
            or report["model"] != name
            or report["seed"] != seed
            or report["epoch"] != selected[name]["epoch"]
            or report["split"] != "test"
            or report["masked"]["folds"] != 5
        ):
            raise ValueError(f"Wrong evaluation for {name}")
        for view in ("clean", "masked"):
            p = report[view]["pooled"]
            obj, desc, link = p['object_category'], p['description'], p['link/legacy_5']
            values = [
                obj["accuracy"],
                obj["macro_f1"],
                p["coords_mae_m"],
                p["size_mae_m"],
                p["relative_distance_mae_m"],
                p.get("region", {}).get("micro_f1"),
            ]
            rows.append(f"|{name}|{report['epoch']}|{view}|" + "|".join(map(fmt, values)) + "|")
            values = [v[k] for v in (desc, p['raw_text']) for k in ('strict_top1', 'mrr_avg_rank')]
            retrieval.append(f"|{name}|{view}|" + "|".join(map(fmt, values)) + f"|{desc['n']}|")
            values = [link['strict_top1'], 0.2, link['mrr_avg_rank'], sum(1 / i for i in range(1, 6)) / 5]
            links.append(
                f"|{name}|{view}|"
                + "|".join(map(fmt, values))
                + f"|5|{link['n']}/{link['attempted']}|{fmt(link['coverage'])}|"
            )
    rows.extend(
        [
            "",
            *retrieval,
            "",
            *links,
            "",
            "完整输入衡量已记录信息的保留，遮蔽输入衡量缺失信息的恢复。"
            "原文本基线始终读取完整文本。语义余弦仅供各模型内部诊断。",
            "",
            "负例仅表示转换图未记录该关系。候选检索无法推断实际通行性或导航成功率。"
            "单个种子只支持初步诊断。逐建筑、各类别和各字段统计见 evaluation_test.json。",
        ]
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")


def summarize(root, result, table, name, split):
    import csv
    import statistics

    from .config import EVAL, VERSION

    rows, paired = [], {}
    reference = None
    for file in sorted(root.glob(f'*/seed_*/{name}/evaluation_{split}.json')):
        run = file.parent
        c = read(run / 'manifest.json')
        report = read(file)
        protocol = report['protocol']
        mask = report['mask_protocol']
        key = (protocol, mask, report['inputs'])
        if (
            c['version'] != VERSION
            or report['version'] != VERSION
            or report['model'] != name
            or report['split'] != split
            or protocol != c['protocol']
            or protocol['evaluation']['protocol'] != EVAL
            or mask != c['settings']['training']['mask_protocol']
            or reference is not None
            and key != reference
        ):
            raise ValueError(f'Incompatible scoring, data, text, task scope or mask at {file}')
        reference = key
        state = load(run / 'best_common.pt')
        check_best(run, state)
        if (
            report['checkpoint'] != file_info(run / 'best_common.pt')
            or report['epoch'] != state['epoch']
            or report['selection_status'] != state['selection_status']
            or report['seed'] != c['seed']
        ):
            raise ValueError('Report does not match frozen checkpoint')
        p = report['clean']['pooled']
        g = p.get('global', {})
        model = run.parents[1].name
        rows.append(
            dict(
                model=model,
                seed=c['seed'],
                epoch=state['epoch'],
                status=report['selection_status'],
                local_f1=p['object_category']['macro_f1'],
                horizontal_m=p['horizontal_m'],
                region_f1=p['region']['macro_f1'],
                region_nz_mae=p['region']['nonzero_mae'],
                global_f1=g.get('macro_f1'),
                global_mae=g.get('count_mae'),
                constant_mae=p.get('constant', {}).get('count_mae'),
                scale_mae=p.get('scale', {}).get('count_mae'),
                pair_f1=p['region_pair_region_only']['macro_f1'],
                fusion_f1=p.get('region_pair_with_global', {}).get('macro_f1'),
                hard_mrr=report['masked']['pooled']['link/hard_same_region']['mrr_avg_rank'],
                encoder=c['encoder_parameters'],
                heads=c['head_parameters'],
            )
        )
        paired[model, c['seed']] = report['clean']['maps']
    if not rows:
        raise ValueError('No completed evaluations for this text backend and split')
    for path in (table, result):
        path.parent.mkdir(exist_ok=True, parents=True)
    with table.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f'# H3 静态记忆评测 · {name} · {split}',
        '',
        '每行使用对应种子的验证选轮。未通过门槛的结果仅供诊断。困难连接使用遮蔽视图和同区域候选。其余指标使用完整地图。',
        '',
        '|' + '|'.join(rows[0]) + '|',
        '|' + '---|' * len(rows[0]),
    ]
    for row in rows:
        lines.append(
            '|' + '|'.join(str(v) if isinstance(v, (str, int)) else fmt(v) for v in row.values()) + '|'
        )
    lines.extend(['', '## 多种子与逐建筑差异', ''])
    for model in sorted(set(r['model'] for r in rows)):
        records = [r for r in rows if r['model'] == model]
        if len(records) > 1:
            lines.append(f"### {model}，{len(records)} 个种子")
            for key in (
                'local_f1',
                'region_f1',
                'region_nz_mae',
                'global_f1',
                'global_mae',
                'pair_f1',
                'hard_mrr',
            ):
                values = [r[key] for r in records if r[key] is not None]
                if len(values) > 1:
                    lines.append(
                        f"- {key} 均值 {statistics.mean(values):.4f}，样本标准差 {statistics.stdev(values):.4f}"
                    )
    for (model, seed), maps in paired.items():
        for base in ('E1', 'E3'):
            if base == model or (base, seed) not in paired:
                continue
            ref = paired[base, seed]
            for key in ('region', 'region_pair_region_only', 'object_category'):
                diffs = [
                    m[key]['macro_f1'] - ref[s][key]['macro_f1']
                    for s, m in maps.items()
                    if m[key]['macro_f1'] is not None and ref[s][key]['macro_f1'] is not None
                ]
                if diffs:
                    lines.append(
                        f"- {model} 相对 {base}，种子 {seed}，{key} 逐建筑 F1 平均差 "
                        f"{statistics.mean(diffs):+.4f}，改善 {sum(x > 0 for x in diffs)}/{len(diffs)} 栋。"
                    )
    result.write_text('\n'.join(lines) + '\n')
