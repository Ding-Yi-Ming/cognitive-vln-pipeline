"""Verify the replay journal and summarize which choice identity persists."""
import argparse
import csv
import json
from pathlib import Path

from scripts.audit_qwen_choice_bias import FACTORS, MODELS, MODES, design, load_source

from cognitive_vln.io import read_json, write_json


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(out, source):
    cases, fingerprints = load_source(source)
    assert read_json(out/"protocol.json")["source_files"] == fingerprints
    originals, trials, exposures = [], [], []
    for model in MODELS:
        with (out/f"{model}.jsonl").open(encoding="utf-8") as file:
            journal = {r["key"]:r for r in map(json.loads, file)}
        assert set(journal) == {case["key"] for case in cases[model]}
        forwards = 0
        for case in cases[model]:
            stored = journal[case["key"]]
            replays = stored["replays"]
            expected = list(design(case))
            assert len(expected) == len(replays)
            forwards += len(replays)
            base = replays[0]
            originals.append({"model": model, "mode": case["mode"], "episode": case["episode"],
                              "index": case["index"], "winner_matches_archive":
                                  base["winner_letter"] == case["original_winner"],
                              "logits_match_archive": base["scoring"]["scores"] == case["original_logits"]})
            goals = {r["id"]: r["goal"] for r in stored["candidates"]}
            assert len(set(goals.values())) == len(goals)
            base_choice = base["winner_target"]
            for replay, (factor, trial, request, display, targets) in zip(replays, expected):
                assert (replay["factor"], replay["trial"], replay["request"], replay["display_letters"],
                        replay["display_original_targets"]) == (factor, trial, request, display, targets)
                letter = replay["winner_letter"]
                position = replay["winner_position"]
                assert letter == max(request["ids"], key=replay["scoring"]["scores"].__getitem__)
                assert display[position-1] == letter and targets[position-1] == replay["winner_target"]
                if factor == "original":
                    continue
                target = replay["winner_target"]
                double_unique = len(base["top_tied_letters"]) == len(replay["top_tied_letters"]) == 1
                row = {"model": model, "mode": case["mode"], "episode": case["episode"], "decision": case["index"],
                       "factor": factor, "trial": trial, "candidate_count": len(display),
                       "baseline_goal": goals[base_choice], "baseline_letter": base["winner_letter"],
                       "baseline_position": base["winner_position"], "chosen_goal": goals[target],
                       "chosen_letter": letter, "chosen_position": position,
                       "target_retained": target == base_choice, "letter_retained": letter == base["winner_letter"],
                       "position_retained": position == base["winner_position"], "both_top_logits_unique": double_unique}
                alternative = "letter_retained" if factor == "letter" else "position_retained"
                assert not (row["target_retained"] and row[alternative])
                trials.append(row)
                if factor == "letter":
                    for lab, identity in zip(display, targets):
                        exposures.append({"model": model, "mode": case["mode"], "letter": lab,
                                          "goal": goals[identity], "selected": lab == letter})
        assert read_json(out/model/"complete.json") == {"cases": len(cases[model]), "forwards": forwards}
    return originals, trials, exposures


def sum_bias(trials):
    n = len(trials)
    result = {"n": n}
    for trait in ("target", "letter", "position"):
        result[f"{trait}_retained"] = sum(t[f"{trait}_retained"] for t in trials)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/v3-qwen-only"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/v3-choice-bias"))
    args = parser.parse_args()
    originals, trials, exposures = load(args.output, args.source)
    out = args.output

    groups = [("全部", "全部"), *((model, "全部") for model in MODELS),
              *((model, mode) for model in MODELS for mode in MODES)]
    rows = []
    for model, mode in groups:
        group = [r for r in trials if model in {"全部", r["model"]} and mode in {"全部", r["mode"]}]
        for factor in FACTORS:
            subset = [r for r in group if r["factor"] == factor]
            for scope in ("全部", "双方最高值唯一"):
                subset_ = subset if scope == "全部" else [r for r in subset if r["both_top_logits_unique"]]
                rows.append({"model": model, "mode": mode, "factor": factor, "scope": scope, **sum_bias(subset_)})

    exposure_rows = []
    for model in MODELS:
        model_rows = [r for r in exposures if r["model"] == model]
        for goal in ("全部候选", "STOP", "REPLAN"):
            scope = [r for r in model_rows if goal in {"全部候选", r["goal"]}]
            for letter in sorted({r["letter"] for r in scope}):
                examples = [r for r in scope if r["letter"] == letter]
                exposure_rows.append({"model": model, "scope": goal, "letter": letter,
                                      "presented": len(examples), "selected": sum(r["selected"] for r in examples)})
    csv_file(out/"summary.csv", rows)
    csv_file(out/"counterfactuals.csv", trials)
    csv_file(out/"letter_exposure.csv", exposure_rows)
    csv_file(out/"original_reproduction.csv", originals)
    write_json(out/"summary.json", {"original_requests": len(originals),
                                    "original_reproduced": sum(r["winner_matches_archive"] for r in originals),
                                    "original_exact_logits": sum(r["logits_match_archive"] for r in originals),
                                    "forwards": len(originals)+len(trials), "stats": rows})
    factor_names = {"letter": ("只改字母", "letter"), "order": ("只改顺序", "position")}
    original_match = sum(r["winner_matches_archive"] for r in originals)
    logits_match = sum(r["logits_match_archive"] for r in originals)
    report = ["# Qwen 候选字母与显示顺序偏置", "",
              "使用 332 条已保存的带地图独立决策请求。0.8B 重放自己原来的 195 条，2B 重放自己的 137 条。"
              "原始指令、环境、历史、局部拓扑和候选语义证据均逐条核验。模型参数与线上实验一致，运行中只调用模型。",
              "", "每条请求先原样重放，再在原有字母集合中换标签，或保持目标和字母绑定并重排候选行。"
              "每个因素最多三次，且每次都移动全部标签或全部候选位置。三候选的请求各有两次。"
              "计分 ID 列表及最高值并列的处理保持原样。",
              "", f"原样重放有 {original_match}/{len(originals)} 次复现归档选择，{logits_match}/{len(originals)} 次完整 logits 一致。"
              f"共 {len(originals)+len(trials)} 次模型前向。下表以本次原样重放为基准。"
              "同一条请求的多个变体属于配对观测。",
              "", "| 模型 | 模式 | 改动 | 重放次数 | 原目标保留 | 原字母或原位置保留 |",
              "|---|---|---|---:|---:|---:|"]
    for r in rows:
        if r["scope"] != "全部":
            continue
        factor, trait = factor_names[r["factor"]]
        n, target, other = r["n"], r["target_retained"], r[f"{trait}_retained"]
        report.append(f'| {r["model"]} | {r["mode"].capitalize()} | {factor} | {n} | '
                      f'{target}/{n} ({target/n:.1%}) | {other}/{n} ({other/n:.1%}) |')
    report.extend(["", "## 双方最高 logit 均唯一的请求", "",
                   "| 模型 | 改动 | 次数 | 原目标保留 | 原字母或原位置保留 |",
                   "|---|---|---:|---:|---:|"])
    for r in rows:
        if r["scope"] != "双方最高值唯一" or r["mode"] != "全部":
            continue
        factor, trait = factor_names[r["factor"]]
        n, target, other = r["n"], r["target_retained"], r[f"{trait}_retained"]
        report.append(f'| {r["model"]} | {factor} | {n} | {target/n:.1%} | {other/n:.1%} |')
    report.extend(["", "## STOP 选择变化", "",
                   "| 模型 | 改动 | 原先选 STOP 后改选 | 原先选其他后改选 STOP |",
                   "|---|---|---:|---:|"])
    for model in MODELS:
        for factor, (label, _) in factor_names.items():
            group = [r for r in trials if r["model"] == model and r["factor"] == factor]
            stops = [r for r in group if r["baseline_goal"] == "STOP"]
            other = [r for r in group if r["baseline_goal"] != "STOP"]
            lost = sum(r["chosen_goal"] != "STOP" for r in stops)
            gained = sum(r["chosen_goal"] == "STOP" for r in other)
            report.append(f"| {model} | {label} | {lost}/{len(stops)} | {gained}/{len(other)} |")
    report.extend(["", "## 实际重放示例", ""])
    for factor, (label, trait) in factor_names.items():
        for model in MODELS:
            example = next((r for r in trials if r["factor"] == factor and r["model"] == model
                            and r[f"{trait}_retained"] and r["both_top_logits_unique"]), None)
            if example:
                a, b = ("letter", "letter") if trait == "letter" else ("position", "position")
                report.append(f'- {model} {label}，任务 {example["episode"]} 第 {example["decision"]+1} 次决策。'
                              f'原来选 {example["baseline_goal"]}，变体选 {example["chosen_goal"]}。'
                              f'原值 {example[f"baseline_{a}"]}，变体值 {example[f"chosen_{b}"]}。')
    report.extend(["", "[逐条配对结果](counterfactuals.csv) · [按字母统计](letter_exposure.csv) · "
                   "[0.8B 完整请求和 logits](0.8B.jsonl) · [2B 完整请求和 logits](2B.jsonl)"])
    (out/"REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(out/"REPORT.md")


if __name__ == "__main__":
    main()
