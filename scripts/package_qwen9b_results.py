"""Package the two 9B navigation runs and the completed candidate-bias experiment."""
import argparse
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import shutil

from scripts.package_qwen_cases import EVALUATION_FILES, RUN_FILES, archive_cases, copy_files, decision_page, plot_case
from scripts.package_v3 import copy_capture, page

from cognitive_vln.habitat import Habitat
from cognitive_vln.io import file_digest, read_json, write_json
from cognitive_vln.pipeline.cli import annotation, scene
from cognitive_vln.v2.geometry import Floor


MODEL = "9B"
RUNS = {"full": Path("mapped/full"), "mapless": Path("mapless/Qwen3.5-9B")}


def copy_navigation(source, dest, tasks):
    copy_files(source, dest, ("REPORT.md", "comparison.csv", "episodes_9b.csv", "verification.json",
                              "mapped.log", "mapless.log"))
    copy_files(source/"mapped", dest/"mapped", RUN_FILES)
    copy_files(source/"mapless", dest/"mapless", ("protocol.json",))
    records = {}
    for mode, path in RUNS.items():
        src, dst = source/path, dest/path
        copy_files(src, dst, EVALUATION_FILES+(("model.json", "worker.log") if mode=="mapless" else ()))
        if read_json(dst/"summary.json")["episodes"] != len(tasks):
            raise ValueError(f"Incomplete navigation run: {mode}")
        rows = {}
        for episode in tasks:
            eid = episode["id"]
            name = f"{eid}.json"
            copy_files(src/"episodes", dst/"episodes", (name,))
            row = read_json(dst/"episodes"/name)
            if row["episode_id"] != eid or row["instruction"] != episode["instruction"]:
                raise ValueError(f"Task mismatch: {mode} {eid}")
            if mode=="mapless":
                original = (src/"rgb"/eid).resolve()
                target = dst/"rgb"/eid
                target.mkdir(parents=True)
                for step in row["decisions"]:
                    image = Path(step["input"]["image"]).resolve()
                    if image.parent != original or image.suffix.lower() != ".jpg":
                        raise ValueError(f"Unexpected model image: {image}")
                    shutil.copy2(image, target/image.name)
            rows[eid] = row
        records[MODEL, mode] = rows
    return records


def copy_bias(source, dest, ids):
    models = ("0.8B", "2B")
    copy_files(source, dest, ("REPORT.md", "summary.csv", "summary.json", "counterfactuals.csv",
                              "letter_exposure.csv", "original_reproduction.csv", "protocol.json",
                              "run.log", *(f"{m}.jsonl" for m in models)))
    for model in models:
        copy_files(source/model, dest/model, ("model.json", "complete.json"))
    by_case = defaultdict(list)
    records = Counter()
    summary = defaultdict(Counter)
    keys = set()
    for model in models:
        with (dest/f"{model}.jsonl").open(encoding="utf-8") as journal:
            for line in journal:
                row = json.loads(line)
                eid = row["episode"]
                if eid not in ids or row["model"] != model or row["key"] in keys:
                    raise ValueError(f'Unexpected bias replay {row["key"]}')
                keys.add(row["key"])
                by_case[eid].append(line)
                reference = row["replays"][0]["winner_target"]
                records["originals"] += 1
                records["forwards"] += len(row["replays"])
                for variant in row["replays"][1:]:
                    factor = variant["factor"]
                    summary[eid, model, factor]["trials"] += 1
                    summary[eid, model, factor]["same_target"] += variant["winner_target"] == reference
    expected = read_json(dest/"summary.json")
    if set(by_case) != set(ids) or records != {"originals": expected["original_requests"],
                                              "forwards": expected["forwards"]}:
        raise ValueError("Incomplete offline bias journals")
    (dest/"by-episode").mkdir()
    for eid, lines in by_case.items():
        (dest/"by-episode"/f"{eid}.jsonl").write_text("".join(lines), encoding="utf-8")
    return records, summary


def make_case(out, task, records, reference, floor, sim, bias):
    eid = task["id"]
    folder = out/"cases"/eid
    folder.mkdir(parents=True)
    plot_case(folder, eid, records, reference, floor, models=(MODEL,), modes=tuple(RUNS))
    body = ('<p><a href="../../index.html#cases">返回全部案例</a></p>'
            f'<p>{escape(task["instruction"])}</p><img src="trajectories.png" alt="两组 9B 真实导航轨迹">'
            '<p>底图和参考路线用于离线对照。无地图组附原始模型全景输入，带地图组附前视动作复放。</p>')
    body += '<p><a href="#9B-full">带地图 Full</a> · <a href="#9B-mapless">无地图</a> · <a href="#bias">字母和顺序</a></p>'
    body += "".join(decision_page(out, folder, MODEL, mode, records[MODEL, mode][eid], sim,
                                  target=out/"navigation"/relative)
                    for mode, relative in RUNS.items())
    body += (f'<h2 id="bias">0.8B 与 2B 离线重放</h2><p><a href="../../choice-bias/by-episode/{eid}.jsonl">'
             '本任务的全部实际请求和 logits</a></p>'
             '<table><thead><tr><th>模型</th><th>改动</th><th>保留原目标</th></tr></thead><tbody>')
    for model in ("0.8B", "2B"):
        for factor, label in (("letter", "只改字母"), ("order", "只改顺序")):
            r = bias[eid, model, factor]
            body += f'<tr><td>{model}</td><td>{label}</td><td>{r["same_target"]}/{r["trials"]}</td></tr>'
    page(folder/"index.html", f"任务 {eid}", body+"</tbody></table>")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root, out = args.artifacts, args.output
    archive = out.with_suffix(".zip")
    if out.exists() or archive.exists():
        raise FileExistsError(out)
    for status in ("v3-qwen9b/mapped.exit", "v3-qwen9b/mapless.exit", "v3-choice-bias/exit"):
        if (root/status).read_text().strip() != "0":
            raise ValueError(f"Incomplete experiment: {status}")

    source = root/"v3-qwen9b"
    mapped = read_json(source/"mapped"/"protocol.json")
    plain = read_json(source/"mapless"/"protocol.json")
    tasks = mapped["split"]["evaluation"]
    ids = [e["id"] for e in tasks]
    map_path = root/"v3-run"/"map"/"map.json"
    if len(set(ids)) != 20 or ids != plain["episode_ids"] or file_digest(map_path) != mapped["map_sha256"]:
        raise ValueError("Navigation protocols differ in case split or map")
    records = copy_navigation(source, out/"navigation", tasks)
    counts, bias = copy_bias(root/"v3-choice-bias", out/"choice-bias", ids)

    copy_files(map_path.parent, out/"map", ("map.json", "construction.json"))
    data = read_json(map_path)
    copy_capture(Path(data["capture_root"]), out/"capture")
    cfg = mapped["settings"]
    refs = annotation(cfg["reference"])
    floor = Floor.load(data["floor_maps"][0])
    sensors = {**cfg["sensors"], "panoramic": False}
    with Habitat(scene(cfg).path, cfg["seed"], cfg["gpu"], sensors=sensors) as sim:
        for i, task in enumerate(tasks, 1):
            print(f'{i}/{len(tasks)}: {task["id"]}', flush=True)
            make_case(out, task, records, refs[task["id"]]["locations"], floor, sim, bias)

    body = ('<p>同一批 20 条 R2R-CE 任务。包括 9B 带地图 Full、9B 无地图，'
            '以及 0.8B 与 2B 的字母和顺序离线重放。</p>'
            '<p><a href="navigation/REPORT.md">9B 实测报告</a> · '
            '<a href="navigation/episodes_9b.csv">9B 逐任务指标</a> · '
            '<a href="choice-bias/REPORT.md">字母和顺序报告</a> · '
            '<a href="choice-bias/counterfactuals.csv">逐变体结果</a> · '
            '<a href="map/map.json">V3 地图</a> · '
            '<a href="capture/frames-rgb.json">建图 RGB 索引</a></p>'
            '<h2 id="cases">全部 20 条任务</h2><ul>')
    body += "".join(f'<li><a href="cases/{e["id"]}/index.html">{e["id"]}</a> {escape(e["instruction"])}</li>'
                    for e in tasks) + "</ul>"
    page(out/"index.html", "9B 导航与 Qwen 字母顺序实验", body)
    write_json(out/"manifest.json", {"episodes": ids, "navigation_runs": list(RUNS),
                                    "navigation_episode_logs": 2*len(tasks), "choice_bias": counts})
    archive_cases(out, archive, ids)
    print(archive, flush=True)


if __name__ == "__main__":
    main()
