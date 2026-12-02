"""Package frozen V3 evidence, complete navigation traces, and RGB-only cases."""
import argparse
from collections import Counter
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image

from cognitive_vln.habitat import Habitat
from cognitive_vln.io import read_json, write_json
from cognitive_vln.pipeline.cli import annotation, scene
from cognitive_vln.v3.evaluate import write_table
from cognitive_vln.v2.geometry import Floor

MODES = {"baseline": "V2 Baseline", "full": "V3 Full", "compact": "V3 Compact"}
COLORS = {"baseline": "#777472", "full": "#1767a1", "compact": "#c9692c"}
STYLE = """body{max-width:1040px;margin:36px auto;padding:0 22px;font:16px/1.55 system-ui;color:#253243}
a{color:#155f8a}h1,h2{line-height:1.22}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f7;padding:12px}
summary{cursor:pointer;color:#155b7b}details{margin:12px 0;border-top:1px solid #dce3e9;padding-top:8px}img{max-width:100%}
table{border-collapse:collapse}th,td{padding:5px 10px;border-bottom:1px solid #c5d0d8;text-align:left}.frames img{width:190px}"""


def page(path, title, body):
    path.write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8">'
                    f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>{escape(title)}</title><style>{STYLE}</style>'
                    f'<main><h1>{escape(title)}</h1>{body}</main></html>', encoding="utf-8")


def dump(obj):
    return "<pre>" + escape(json.dumps(obj, ensure_ascii=False, indent=2)) + "</pre>"


def path_xz(points):
    return np.asarray(points)[:, [0, 2]]


def ground(ax, floor):
    img = np.zeros((*floor.nav.shape, 3))
    img[:] = [.96, .96, .95]
    img[floor.free] = [.90, .90, .86]
    img[floor.nav] = [.85, .93, .91]
    img[floor.occupied] = [.65, .68, .66]
    x, z = floor.origin * floor.cell
    width, height = np.array(floor.nav.shape) * floor.cell
    ax.imshow(img.transpose(1, 0, 2), extent=(x, x+width, z+height, z), interpolation="nearest")
    ax.set(xlabel="x (m)", ylabel="z (m)", aspect="equal")


def plot_maps(out, old, new):
    nodes = new["geometry"]["nodes"]
    for row in new["floor_maps"]:
        floor = Floor.load(row)
        suffix = f"floor{floor.id:02d}.png"
        fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
        ground(ax, floor)
        ax.set_title("V3 decision topology")
        edges = new["geometry"]["edges"]
        paths = [[edges[e]["path"] for e in r["geometry_edges"]]
                 for r in new["decision_graph"]["edges"].values()
                 if nodes[r["from"]]["floor"] == nodes[r["to"]]["floor"] == floor.id]
        ax.add_collection(LineCollection([path_xz(p) for paths_ in paths for p in paths_],
                                         colors="#307d94", linewidths=.85, alpha=.7))
        for key in new["decision_graph"]["nodes"]:
            node = nodes[key]
            if node["floor"] == floor.id:
                x, _, z = node["position"]
                ax.scatter(x, z, s=12, color="#194f71")
                ax.annotate(key, (x, z), fontsize=5, xytext=(2, 3), textcoords="offset points")
        fig.savefig(out/f"v3-decision-{suffix}", dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(17, 8), layout="constrained")
        for ax in axes:
            ground(ax, floor)
        legacy = [item["position"] for item in old["semantic"]["entities"].values()
                  if item.get("position") and abs(item["position"][1]-floor.y)<2]
        if legacy:
            axes[0].scatter(*path_xz(legacy).T, color="#b36c40", s=20)
        axes[0].set_title(f"V2 • geometry and {len(legacy)} spatial landmarks")
        axes[0].add_collection(LineCollection([path_xz(edge["path"]) for edge in edges.values()
                                                if nodes[edge["from"]]["floor"] == floor.id],
                                               colors="#68877b", linewidths=.5, alpha=.45))
        ax = axes[1]
        region_colors = dict(zip(new["semantic"]["regions"], plt.get_cmap("tab10").colors))
        for key, region in new["semantic"]["regions"].items():
            positions = [nodes[n]["position"] for n in region["nodes"] if nodes[n]["floor"] == floor.id]
            if positions:
                x, z = path_xz(positions).T
                ax.scatter(x, z, color=region_colors[key], s=22, label=key)
        entities = new["semantic"]["entities"]
        for entity in entities.values():
            anchor = entity["anchor"] or next((t["node"] for t in entity["targets"]), None)
            if not anchor or nodes[anchor]["floor"] != floor.id:
                continue
            x, _, z = entity["position"]
            ax.scatter(x, z, marker="x", color="#482c3a", s=15)
            for target in entity["targets"]:
                tx, _, tz = nodes[target["node"]]["position"]
                ax.plot([x, tx], [z, tz], color="#78475b", alpha=.30, linewidth=.65)
            if entity["threshold"]:
                px, _, pz = nodes[entity["threshold"]]["position"]
                ax.scatter(px, pz, marker="s", s=36, facecolors="none", edgecolors="#1a4d80")
        for relation in new["semantic"]["relations"].values():
            paths = [path_xz(edges[key]["path"]) for key in relation.get("edges", [])
                     if nodes[edges[key]["from"]]["floor"]==floor.id]
            if paths:
                ax.add_collection(LineCollection(paths, colors="#714a91", linewidths=1.45, alpha=.7,
                                                 linestyles="dotted"))
        ax.set_title("V3 • regions, landmarks (×), approaches, doors (□), verified relation paths (⋯)")
        ax.legend(loc="best", fontsize=7, framealpha=.92)
        fig.savefig(out/f"v2-v3-semantic-{suffix}", dpi=160)
        plt.close(fig)


def copy_capture(capture, destination):
    destination.mkdir()
    frames = read_json(capture/"frames.json")
    for frame in frames:
        for view in frame["views"].values():
            image = Path(view["rgb"])
            path = destination/image
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(capture/image, path)
            view.pop("depth", None)
    write_json(destination/"frames-rgb.json", frames)
    for pattern in ("teacher_trajectories.jsonl", "split.json", "capture.json", "config.json", "action-*.json", "view-*.jpg"):
        for source in sorted(capture.glob(pattern)):
            shutil.copy2(source, destination/source.name)


def counts(data):
    entities = data["semantic"]["entities"]
    return {
        "geometry_nodes": len(data["geometry"]["nodes"]),
        "geometry_edges": len(data["geometry"]["edges"]),
        "decision_nodes": len(data["decision_graph"]["nodes"]),
        "decision_edges": len(data["decision_graph"]["edges"]),
        "entities": len(entities),
        "localized_entities": sum(e.get("position") is not None for e in entities.values()),
        "direct_navigation_anchors": sum(bool(e.get("anchor")) for e in entities.values()),
        "relations": len(data["semantic"]["relations"]),
        "regions": len(data["semantic"]["regions"]),
        "localized_bathrooms": sum(row.get("category")=="bathroom" for row in data["semantic"]["regions"].values()),
    }


def comparisons(out, summaries):
    rows = []
    for mode, label in MODES.items():
        s = summaries[mode]
        a = s["arrivals"]
        for radius, values in s["threshold_metrics"].items():
            rows.append({"mode": label, "threshold_m": float(radius), **values,
                         "candidate_recall": s["candidate_recall"],
                         "correct_selection_given_offered": s["correct_selection_given_offered"],
                         "reference_eligible": s["eligible_decisions"],
                         "reference_offered": s["offered_decisions"],
                         "reference_selected": s["selected_decisions"],
                         "movement_arrival_rate": a["arrived_movement"]/max(a["attempted_movement"], 1),
                         "known_arrival_rate": a["arrived_known"]/max(a["attempted_known"], 1),
                         **a, "total_input_tokens": s["total_input_tokens"],
                         "input_tokens_per_decision": s["input_tokens_per_model_decision"],
                         "model_calls": s["model_calls"], "model_seconds": s["total_model_seconds"],
                         "seconds_per_decision": s["seconds_per_model_decision"]})
    write_table(out/"comparison.csv", rows)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4), layout="constrained")
    for mode, s in summaries.items():
        for ax, radius in zip(axs, ("3", "0.75")):
            ax.scatter(s["input_tokens_per_model_decision"], s["threshold_metrics"][radius]["sr"]*100,
                       color=COLORS[mode], s=64, label=MODES[mode])
            ax.set(xlabel="Mean input tokens / decision", ylabel="Success rate (%)", title=f"{radius} m")
            ax.set_ylim(0, 100)
    axs[0].legend(frameon=False, loc="upper left")
    fig.savefig(out/"figures"/"information-cost.png", dpi=160)
    plt.close(fig)
    return rows


def select_report_cases(rows):
    ids = list(rows["full"])
    def rank(eid):
        return [rows[m][eid]["threshold_metrics"]["0.75"]["sr"] for m in MODES]
    success = next((e for e in ids if rank(e)==[0, 1, 1]), "2889")
    full_only = next((e for e in ids if rank(e)[1:]==[1, 0]), None)
    compact_only = next((e for e in ids if rank(e)[1:]==[0, 1]), None)
    cases = dict.fromkeys(e for e in (success, full_only, compact_only, "5152") if e)
    for e in ids:
        if len(cases) >= 3:
            break
        cases[e] = None
    return list(cases)


def replay_frames(sim, row, destination):
    steps = row["steps"]
    observation = sim.reset(steps[0]["position"], steps[0]["rotation_xyzw"])
    indices = {0, len(steps)-1, *(d["action_index_start"] for d in row["decisions"])}
    frames = {}
    destination.mkdir()
    for i, record in enumerate(steps):
        if i:
            observation = sim.step(record["action"])
        actual = sim.steps[-1]
        if not (np.allclose(actual["position"], record["position"], atol=1e-5)
                and abs(np.dot(actual["rotation_xyzw"], record["rotation_xyzw"])) > .99999
                and actual.get("collided") == record.get("collided")):
            raise ValueError(f"Replay diverged at {row['episode_id']} action {i}")
        if i in indices:
            name = f"{i:03d}.jpg"
            Image.fromarray(observation["rgb"]).save(destination/name, quality=86)
            frames[i] = f"{destination.name}/{name}"
    return frames


def make_case(out, eid, rows, reference, floor, sim):
    folder = out/"cases"/eid
    folder.mkdir(parents=True)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    ground(ax, floor)
    ax.set_title(f"Actual navigation trajectories • {eid}")
    ax.plot(*path_xz(reference).T, "--", color="#535748", lw=1, label="Reference • offline scoring")
    for mode in MODES:
        trajectory = path_xz([s["position"] for s in rows[mode][eid]["steps"]])
        ax.plot(*trajectory.T, color=COLORS[mode], lw=1.6, label=MODES[mode])
        ax.scatter(*trajectory[-1], color=COLORS[mode], s=24)
    ax.scatter(*path_xz(reference)[0], marker="o", color="#263536", s=20, label="Start")
    ax.legend(loc="best", fontsize=8, framealpha=.94)
    fig.savefig(folder/"trajectories.png", dpi=145)
    plt.close(fig)
    case = f'<p>{escape(rows["full"][eid]["instruction"])}</p><img src="trajectories.png" alt="实际轨迹">'
    case += "<p>参考路线用于离线评测。RGB 由日志动作复放，位姿与碰撞标志逐步核对。</p>"
    for mode, label in MODES.items():
        row = rows[mode][eid]
        a, b = (row["threshold_metrics"][r] for r in ("3", "0.75"))
        err = f'{a["ne_m"]:.2f} m' if a["ne_m"] is not None else "不可达"
        case += (f'<h2>{label}</h2><p>终止 {escape(row["terminal"])}，终点误差 {err}，'
                 f'3 m SR {a["sr"]}，0.75 m SR {b["sr"]}。'
                 f' <a href="../../evaluation/{mode}/episodes/{eid}.json">完整 JSON</a></p>')
        if mode=="baseline":
            continue
        frames = replay_frames(sim, row, folder/mode)
        for d in row["decisions"]:
            start, end = d["action_index_start"], d["action_index_end"]
            request = d["scoring"].get("input")
            choices = {"selected": d["selected_id"], "raw_logits": d["scoring"].get("scores"),
                       "final_scores": d.get("scores"), "masked": d.get("masked_ids"),
                       "input_tokens": d["scoring"].get("input_tokens"), "seconds": d["scoring"].get("seconds")}
            detail = (f'<details><summary>第 {d["index"]+1} 次 · {d["resolution"]} · '
                      f'{escape(d["selected_id"] or "无候选")} · {d["result"]} · 动作 {start}–{end}</summary>')
            detail += "".join(f'<a href="{frames[i]}"><img src="{frames[i]}" alt="动作 {i} 的前视图"></a>'
                              for i in dict.fromkeys((start, end)) if i in frames)
            detail += ("<h3>Qwen 实际请求</h3>"+dump(request)+"<h3>模型 logits 与最终选择</h3>"+dump(choices)
                       +"<h3>计划候选及实际执行</h3>"+dump({"candidates": d["candidates"],
                           "feedback": d.get("executed"), "steps": row["steps"][start+1:end+1]})+"</details>")
            case += detail
    page(folder/"index.html", f"任务 {eid}", '<p><a href="../../index.html">返回索引</a></p>'+case)


def results_report(out, summaries, episodes, cases):
    lines = ["# Cognitive-VLN V3 评测", "",
             "场景 17DRP5sb8fy。五条建图任务，二十条留出任务，冻结 Qwen3.5-0.8B。V2 沿用已记录的运行，V3 Full 和 Compact 实际重跑。远距离输入同时包含区域和拓扑。", "",
             "| 设置 | 阈值 | SR | SPL | NE (m) | OSR | nDTW | 错误停止 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, label in MODES.items():
        for radius, m in summaries[mode]["threshold_metrics"].items():
            lines.append(f'| {label} | {radius} m | {m["sr"]:.0%} | {m["spl"]:.3f} | '
                         f'{m["ne_m"]:.2f} | {m["osr"]:.0%} | {m["ndtw"]:.3f} | {m["wrong_stop_count"]} |')
    lines.extend(["", "| 设置 | 已知路线到达 | 全部移动到达 | 候选召回 | 提供正确方向后的选择准确率 | 每次输入 token | 总输入 token | 调用数 | 推理总秒数 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for mode, label in MODES.items():
        s = summaries[mode]
        a = s["arrivals"]
        lines.append(f'| {label} | {a["arrived_known"]}/{a["attempted_known"]} | {a["arrived_movement"]}/{a["attempted_movement"]} | '
                     f'{s["candidate_recall"]:.1%} | {s["correct_selection_given_offered"]:.1%} | '
                     f'{s["input_tokens_per_model_decision"]:.0f} | {s["total_input_tokens"]:,} | '
                     f'{s["model_calls"]} | {s["total_model_seconds"]:.1f} |')
    full = summaries["full"]["input_tokens_per_model_decision"]
    compact = summaries["compact"]["input_tokens_per_model_decision"]
    lines.extend(["", f"Compact 每次输入相比 Full 减少 {(1-compact/full):.1%}。候选指标为离线参考方向代理，包含可评估决策计数。"
                  "执行到达按真实位移和候选终点距离定义。相同预算的对比包含 V3 语义、检索及执行改动，无法从三组数据单独确定每项改动的因果效应。",
                  "", "## 代表案例与失败分析", "",
                  "[查看全部 20 条测试案例](index.html#cases)", ""])
    for eid in cases:
        notes = []
        for mode, label in MODES.items():
            e = episodes[mode][eid]
            m = e["threshold_metrics"]["0.75"]
            distances = f'NE {m["ne_m"]:.2f} m' if m["ne_m"] is not None else "终点不可达"
            note = f'{label}（{distances}，{e["terminal"]}，0.75 m SR {m["sr"]}）'
            notes.append(note)
        lines.append(f'- [{eid} 完整案例](cases/{eid}/index.html) · '+"，".join(notes)+"。")
    for eid in cases:
        compact, full_run = (episodes[mode][eid] for mode in ("compact", "full"))
        for mode, r in (("Compact", compact), ("Full", full_run)):
            a = r["arrivals"]
            last = next((d for d in reversed(r["decisions"]) if d["result"]=="stop"), None)
            if last:
                choice = next((c for c in last["candidates"] if c["id"]==last["selected_id"]), {})
                cues = list(dict.fromkeys(e.get("label") or e.get("name") or e.get("region") or ""
                                         for e in choice.get("stop_evidence", [])))
                evidence = "、".join(c for c in cues if isinstance(c,str) and c)
                finish = f"停止处依据为 {evidence}。" if evidence else "停止证据见日志。"
            elif r["threshold_metrics"]["0.75"]["osr"]:
                finish = "途中已进入 0.75 m，最终没有在目标处停止。"
            else:
                finish = "全程未进入 0.75 m。"
            lines.append(f'- {eid} {mode} 实际到达 {a["arrived_movement"]}/{a["attempted_movement"]} 个所选移动目标。{finish}')
    for mode, label in MODES.items():
        reached = [eid for eid, r in episodes[mode].items()
                   if r["threshold_metrics"]["0.75"]["osr"] and not r["threshold_metrics"]["0.75"]["sr"]]
        wrong = [eid for eid, r in episodes[mode].items() if r["threshold_metrics"]["0.75"]["wrong_stop"]]
        lines.append(f'- {label} 进入 0.75 m 但未按条件完成的任务为 {", ".join(reached) or "无"}。'
                     f'0.75 m 错误停止为 {", ".join(wrong) or "无"}。')
    lines.extend(["", "5152 的逐步记录用于区分候选方向选择错误与动作执行失败。"
                  "已到达候选节点仍可能偏离任务方向。进入评测半径后继续沿候选路线移动，或在与指令相关的相邻位置停止，都会让 OSR 和 SR 分离。",
                  "", "后续优先检查候选评分是否充分利用路线差异，以及细粒度停止落脚点是否能区分同一地标附近的多个位置。",
                  "", "## 地图和证据约束", "",
                  "V2 的占据栅格、132 个几何节点、476 条有向边和高层拓扑连接被复用。V3 的房间范围及门口连接依据已观测位姿、图像和路径推断。"
                  "场景无逐区域或逐实体人工真值，未给语义准确率；场景参考图及官方轨迹仅用于独立评测与展示。"
                  "原始深度可在服务器复现构建，ZIP 只带 RGB 和溯源记录。",
                  "", "[全部对比指标](comparison.csv) · [地图与日志索引](index.html)"])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/v3-run"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/v2-five"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    archive = out.with_suffix(".zip")
    if out.exists() or archive.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    run = args.run
    evaluation = run/"evaluation"
    data, old = [read_json(root/"map"/"map.json") for root in (run, args.baseline)]
    protocol = read_json(evaluation/"protocol.json")
    config = protocol["settings"]
    summaries = {mode: read_json(evaluation/mode/"summary.json") for mode in MODES}
    expected_ids = [item["id"] for item in protocol["split"]["evaluation"]]
    episodes = {mode: {eid: read_json(evaluation/mode/"episodes"/f"{eid}.json")
                       for eid in expected_ids} for mode in MODES}
    if len(expected_ids)!=20 or any(s["episodes"]!=20 for s in summaries.values()):
        raise ValueError("Expected all 20 held-out tasks in all three settings")
    audit = {}
    for mode in ("full", "compact"):
        decisions = [d for r in episodes[mode].values() for d in r["decisions"]]
        far = [d for d in decisions if d["resolution"] == "region_topology" and d["scoring"].get("input")]
        if not far:
            raise ValueError(f"No far prompts for {mode}")
        scope_unverified = 0
        for d in far:
            actual, _ = json.JSONDecoder().raw_decode(d["scoring"]["input"]["prompt"])
            if actual != d["decision_input"] or not actual["environment"].get("region_network") or not actual["local_topology"]:
                raise ValueError(f"Missing region or topology in a far prompt for {mode}")
            scope_unverified += bool(actual["environment"].get("region_network_scope"))
        audit[mode] = {"actual_prompts_by_resolution": dict(Counter(
            d["resolution"] for d in decisions if d["scoring"].get("input"))),
            "far_prompts_with_both_region_and_topology": len(far),
            "region_connections_unverified_from_current_position": scope_unverified}
    for folder in ("map", "figures", "evaluation", "provenance"):
        (out/folder).mkdir(parents=True, exist_ok=False)
    for p in sorted(evaluation.glob("*")):
        if p.is_dir():
            shutil.copytree(p, out/"evaluation"/p.name, ignore=shutil.ignore_patterns(".run.lock"))
        elif p.suffix in (".json", ".log"):
            shutil.copy2(p, out/"evaluation"/p.name)
    for source in (run/"map/map.json", run/"map/construction.json"):
        shutil.copy2(source, out/"map")
    for p in sorted((args.baseline/"figures").glob("*")):
        if p.name.startswith(("reference", "occupancy", "geometry")):
            shutil.copy2(p, out/"figures")
    for source in (Path("configs/v3.json"), Path("configs/v3-teacher-evidence.json"),
                   Path("docs/v3.md"), run/"build.log", run/"evaluation.log"):
        shutil.copy2(source, out/"provenance")
    write_json(out/"map"/"semantic-comparison.json",
               {"baseline": counts(old), "v3": counts(data), "construction": read_json(run/"map/construction.json")})
    write_json(out/"provenance"/"resolution-audit.json", audit)
    copy_capture(Path(data["capture_root"]), out/"capture")
    git_info = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (out/"provenance"/"source-commit.txt").write_text(git_info+"\n", encoding="utf-8")
    source = subprocess.check_output(["git", "archive", "--format=zip", git_info])
    with zipfile.ZipFile(BytesIO(source)) as committed_code:
        committed_code.extractall(out/"code")
    plot_maps(out/"figures", old, data)
    comparisons(out, summaries)
    refs = annotation(config["reference"])
    floor = Floor.load(data["floor_maps"][0])
    with Habitat(scene(config).path, config["seed"], config["gpu"], sensors=config["sensors"]) as sim:
        for index, eid in enumerate(expected_ids, start=1):
            print(f"Rendering {index}/{len(expected_ids)}: {eid}", flush=True)
            make_case(out, eid, episodes, refs[eid]["locations"], floor, sim)
    results_report(out, summaries, episodes, select_report_cases(episodes))
    body = '<p>场景 17DRP5sb8fy · 5 条建图任务 · 20 条留出任务 · Qwen3.5-0.8B</p>'
    body += '<p><a href="REPORT.md">结果与失败分析</a> · <a href="comparison.csv">完整指标</a> · <a href="map/map.json">V3 完整地图</a> · <a href="map/semantic-comparison.json">语义统计对照</a></p>'
    body += f'<h2 id="cases">全部 {len(expected_ids)} 条测试案例</h2><ul>'+''.join(
        f'<li><a href="cases/{eid}/index.html">{eid}</a> {escape(episodes["full"][eid]["instruction"])}</li>'
        for eid in expected_ids)+'</ul>'
    body += '<h2>地图和结果图</h2><ul>'+''.join(
        f'<li><a href="figures/{file.name}">{file.stem}</a></li>' for file in sorted((out/"figures").glob("*.png")))+'</ul>'
    body += '<h2>完整轨迹和模型输入</h2><ul>'+''.join(
        f'<li>{label} <a href="evaluation/{mode}/student_trajectories.jsonl">完整日志</a> · <a href="evaluation/{mode}/summary.json">评测汇总</a></li>'
        for mode, label in MODES.items())+'</ul>'
    body += '<p><a href="capture/frames-rgb.json">RGB 取证索引</a> · <a href="capture/teacher_trajectories.jsonl">Teacher 记录</a> · <a href="provenance/resolution-audit.json">决策粒度核验</a> · <a href="code/docs/v3.md">代码和复现说明</a></p>'
    page(out/"index.html", "Cognitive-VLN V3 · 统一证据地图", body)
    paths = sorted(path for path in out.rglob("*") if path.is_file())
    prohibited = [path for path in paths if path.suffix.lower() in {".npz", ".npy", ".exr"}
                  or (path.suffix.lower() in {".png", ".jpg", ".tif"} and "depth" in path.stem.lower())]
    if prohibited:
        raise ValueError(f"Depth files in package: {prohibited}")
    checksums = "".join(f'{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n' for path in paths)
    manifest = out/"SHA256SUMS"
    manifest.write_text(checksums, encoding="utf-8")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in [*paths, manifest]:
            bundle.write(path, path.relative_to(out))
    with zipfile.ZipFile(archive) as bundle:
        if error := bundle.testzip():
            raise IOError(f"Corrupt ZIP member {error}")
    print(archive, flush=True)


if __name__ == "__main__":
    main()
