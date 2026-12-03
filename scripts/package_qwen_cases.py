"""Package the matched Qwen-only and mapless V3 runs with RGB evidence."""
import argparse
from html import escape
from html.parser import HTMLParser
from os.path import relpath
from pathlib import Path
import shutil
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.package_v3 import copy_capture, dump, ground, page, path_xz, replay_frames

from matplotlib import pyplot as plt
from PIL import Image

from cognitive_vln.habitat import Habitat
from cognitive_vln.io import file_digest, read_json, write_json
from cognitive_vln.pipeline.cli import annotation, scene
from cognitive_vln.v2.geometry import Floor


MODELS = ("0.8B", "2B")
MODES = {"mapless": ("无地图 RGB", "#c45928"),
         "full": ("带地图 Full", "#1966a3"),
         "compact": ("带地图 Compact", "#127d6c")}
EVALUATION_FILES = ("metrics.csv", "summary.json", "student_trajectories.jsonl")
RUN_FILES = ("protocol.json", "model.json", "worker.log")


def run_path(model, mode):
    return (Path("mapless")/"evaluation"/f"Qwen3.5-{model}" if mode == "mapless"
            else Path("qwen-only")/model/mode)


def copy_files(source, target, names):
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(source/name, target/name)


def copy_runs(out, root, split, map_path):
    copy_files(root/"v3-mapless", out/"mapless",
               ("REPORT.md", "comparison.csv", "paired_episodes.csv", "comparison.json", "evaluation.log"))
    copy_files(root/"v3-mapless"/"evaluation", out/"mapless"/"evaluation", ("protocol.json",))
    copy_files(root/"v3-qwen-only", out/"qwen-only",
               ("REPORT.md", "comparison.csv", "paired_episodes.csv", "decision_audit.json", "decisions.csv",
                "0.8B.log", "2B.log", "config-2b.json"))
    mapless = read_json(out/"mapless"/"evaluation"/"protocol.json")
    ids = [episode["id"] for episode in split["evaluation"]]
    if len(ids) != 20 or len(set(ids)) != 20 or ids != mapless["episode_ids"]:
        raise ValueError("The archive requires the same complete set of twenty tasks")
    map_hash = file_digest(map_path)
    records = {}
    for model in MODELS:
        relative = Path("qwen-only")/model
        source = root/"v3-qwen-only"/model
        copy_files(source, out/relative, RUN_FILES)
        protocol = read_json(source/"protocol.json")
        if (protocol["split"] != split or protocol["map_sha256"] != map_hash
                or protocol["v3_high_level_selection"] != "raw_logit_argmax"):
            raise ValueError(f"Unexpected map, split or policy for {model}")
        for mode in MODES:
            relative = run_path(model, mode)
            source = root/("v3-mapless" if mode == "mapless" else "v3-qwen-only")/Path(*relative.parts[1:])
            target = out/relative
            copy_files(source, target, EVALUATION_FILES + (("model.json", "worker.log") if mode == "mapless" else ()))
            if read_json(target/"summary.json")["episodes"] != 20:
                raise ValueError(f"Incomplete run {model} {mode}")
            if mode == "mapless" and read_json(target/"model.json")["file_hashes"] != read_json(
                    out/"qwen-only"/model/"model.json")["file_hashes"]:
                raise ValueError(f"Model weights differ for {model}")
            rows = {}
            for episode in split["evaluation"]:
                eid = episode["id"]
                name = f"{eid}.json"
                copy_files(source/"episodes", target/"episodes", (name,))
                row = read_json(target/"episodes"/name)
                if row["episode_id"] != eid or row["instruction"] != episode["instruction"]:
                    raise ValueError(f"Mismatched task {eid} in {model} {mode}")
                if mode == "mapless":
                    rgb_root = (source/"rgb"/eid).resolve()
                    case_images = target/"rgb"/eid
                    case_images.mkdir(parents=True)
                    for decision in row["decisions"]:
                        image = Path(decision["input"]["image"]).resolve()
                        if image.parent != rgb_root or image.suffix.lower() != ".jpg":
                            raise ValueError(f"Invalid RGB input {image}")
                        shutil.copy2(image, case_images/image.name)
                rows[eid] = row
            records[model, mode] = rows
    return records


def plot_case(folder, eid, rows, reference, floor, models=MODELS, modes=tuple(MODES)):
    height = 4.5 if len(models) == 1 else 7.8
    fig, axes = plt.subplots(len(models), 1, figsize=(10, height), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    labels = {"mapless": "Mapless RGB", "full": "Mapped Full", "compact": "Mapped Compact"}
    route = path_xz(reference)
    for model, ax in zip(models, axes[:, 0]):
        ground(ax, floor)
        ax.set_title(f"Qwen3.5-{model}")
        ax.plot(*route.T, "--", color="#575757", lw=1, label="Reference • offline")
        offsets = {"mapless": "o", "full": "s", "compact": "x"}
        for mode in modes:
            _, color = MODES[mode]
            trace = path_xz([s["position"] for s in rows[model, mode][eid]["steps"]])
            ax.plot(*trace.T, color=color, lw=1.65, alpha=.86, label=labels[mode])
            ax.scatter(*trace[-1], color=color, marker=offsets[mode], s=32, zorder=4)
        ax.scatter(*route[0], color="#333333", marker="+", s=56, zorder=5)
        ax.legend(loc="best", fontsize=7.5)
    fig.savefig(folder/"trajectories.png", dpi=140)
    plt.close(fig)


def decision_page(out, folder, model, mode, row, sim, target=None):
    eid = row["episode_id"]
    target = out/run_path(model, mode) if target is None else target
    source_json = relpath(target/"episodes"/f"{eid}.json", folder)
    label = MODES[mode][0]
    title = f"{model} · {label}"
    a, b = (row["threshold_metrics"][radius] for radius in ("3", "0.75"))
    ne = f'{a["ne_m"]:.2f} m' if a["ne_m"] is not None else "不可达"
    body = [f'<h2 id="{model}-{mode}">{title}</h2>',
            f'<p>终止状态 {escape(row["terminal"])} · 3 m SR {a["sr"]} · 0.75 m SR {b["sr"]} · '
            f'终点误差 {ne} · {len(row["decisions"])} 次决策 · <a href="{source_json}">完整原始 JSON</a></p>']
    frames = None
    if mode != "mapless":
        frames = replay_frames(sim, row, folder/f"replay-{model}-{mode}")
    for d in row["decisions"]:
        start, end = d["action_index_start"], d["action_index_end"]
        if mode == "mapless":
            request = d["input"]
            goal = d["action"]
            image = target/"rgb"/eid/Path(request["image"]).name
            image_link = relpath(image, folder)
            pictures = (f'<p>模型实际收到的全景 RGB</p><a href="{image_link}">'
                        f'<img src="{image_link}" alt="模型输入全景 RGB" loading="lazy" width="640"></a>')
        else:
            request = d["scoring"]["input"]
            chosen = next(c for c in d["candidates"] if c["id"] == d["selected_id"])
            goal = chosen["goal"]
            pictures = '<p>执行复放的前视 RGB</p><div class="frames">' + "".join(
                f'<a href="{frames[i]}"><img src="{frames[i]}" alt="动作 {i} 的前视图" loading="lazy"></a>'
                for i in dict.fromkeys((start, end)) if i in frames) + "</div>"
        raw = d["scoring"]["scores"]
        details = {"selected_id": d["selected_id"], "goal": goal, "raw_logits": raw,
                   "result": d["result"], "input_tokens": d["scoring"]["input_tokens"],
                   "inference_s": d["scoring"]["seconds"]}
        body.extend([f'<details><summary>第 {d["index"]+1} 次 · {escape(d["selected_id"])} · '
                     f'{escape(goal)} · {escape(d["result"])} · 动作 {start}–{end}</summary>', pictures])
        if mode == "mapless":
            prompt = escape(request["system"]+"\n\n"+request["prompt"])
            body.append(f'<h3>实际提示词</h3><pre>{prompt}</pre>')
        else:
            body.append("<h3>实际地图证据和候选输入</h3>"+dump(d["decision_input"]))
            body.append("<details><summary>实际系统与用户提示词</summary><pre>"
                        +escape(request["system"]+"\n\n"+request["prompt"])+"</pre></details>")
        body.extend(["<h3>选择与原始 logits</h3>", dump(details), "<h3>实际执行</h3>",
                     dump({"feedback": d.get("executed"), "steps": row["steps"][start+1:end+1]}), "</details>"])
    return "".join(body)


def make_case(out, episode, records, reference, floor, sim):
    eid = episode["id"]
    folder = out/"cases"/eid
    folder.mkdir(parents=True)
    plot_case(folder, eid, records, reference, floor)
    body = (f'<p><a href="../../index.html#cases">返回全部案例</a></p>'
            f'<p>{escape(episode["instruction"])}</p>'
            '<img src="trajectories.png" alt="两种 Qwen 模型的导航轨迹">'
            '<p>地图底图和参考路线用于离线对照。无地图组使用实测全景 RGB。'
            '带地图组的前视 RGB 根据实际动作复放，模型在运行时接收地图证据。</p>')
    body += "<p>"+" · ".join(f'<a href="#{model}-{mode}">{model} {label}</a>'
                             for model in MODELS for mode, (label, _) in MODES.items())+"</p>"
    body += "".join(decision_page(out, folder, model, mode, records[model, mode][eid], sim)
                    for model in MODELS for mode in MODES)
    page(folder/"index.html", f"任务 {eid}", body)


class LinkedFiles(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"src", "href"}:
                self.paths.append(urlsplit(value).path)


def archive_cases(out, archive, ids):
    pages = set(out.glob("cases/*/index.html"))
    if pages != {out/"cases"/eid/"index.html" for eid in ids}:
        raise ValueError("Incomplete case pages")
    for html in [out/"index.html", *sorted(pages)]:
        parser = LinkedFiles()
        parser.feed(html.read_text(encoding="utf-8"))
        for link in parser.paths:
            if link:
                path = (html.parent/link).resolve()
                if not path.is_relative_to(out.resolve()) or not path.is_file():
                    raise ValueError(f"Broken package link {html} to {link}")
    paths = sorted(path for path in out.rglob("*") if path.is_file())
    for path in paths:
        ext = path.suffix.lower()
        if ext in {".npz", ".npy", ".exr", ".pgm", ".pfm"}:
            raise ValueError(f"Unexpected sensor file {path}")
        if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            with Image.open(path) as image:
                if "depth" in path.stem.lower() or image.mode not in {"RGB", "RGBA"}:
                    raise ValueError(f"Unexpected image {path}")
    manifest = out/"SHA256SUMS"
    manifest.write_text("".join(f"{file_digest(path)}  {path.relative_to(out)}\n" for path in paths),
                        encoding="utf-8")
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=5) as zip_:
        for path in [*paths, manifest]:
            zip_.write(path, path.relative_to(out))
    with ZipFile(archive) as zip_:
        if damaged := zip_.testzip():
            raise IOError(f"ZIP member failed CRC {damaged}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    root, out = args.artifacts, args.output
    archive = out.with_suffix(".zip")
    if out.exists() or archive.exists():
        raise FileExistsError(out)
    for status in ("v3-mapless/exit", "v3-qwen-only/0.8B.exit", "v3-qwen-only/2B.exit"):
        if (root/status).read_text().strip() != "0":
            raise ValueError(f"Incomplete experiment {status}")
    map_path = root/"v3-run"/"map"/"map.json"
    map_data = read_json(map_path)
    capture = Path(map_data["capture_root"])
    split = read_json(capture/"split.json")
    records = copy_runs(out, root, split, map_path)
    copy_files(map_path.parent, out/"map", ("map.json", "construction.json"))
    copy_capture(capture, out/"capture")
    config = read_json(out/"qwen-only"/"0.8B"/"protocol.json")["settings"]
    references = annotation(config["reference"])
    floor = Floor.load(map_data["floor_maps"][0])
    # The controller receives identical actuation and geometry. Only the front camera is rendered for replay.
    sensors = {**config["sensors"], "panoramic": False}
    tasks = split["evaluation"]
    with Habitat(scene(config).path, config["seed"], config["gpu"], sensors=sensors) as sim:
        for i, episode in enumerate(tasks, 1):
            print(f'{i}/{len(tasks)}: {episode["id"]}', flush=True)
            make_case(out, episode, records, references[episode["id"]]["locations"], floor, sim)
    body = ('<p>场景 17DRP5sb8fy · 同一批 20 条任务 · 0.8B 与 2B</p>'
            '<p><a href="mapless/REPORT.md">无地图报告</a> · <a href="qwen-only/REPORT.md">带地图报告</a> · '
            '<a href="qwen-only/comparison.csv">评测指标</a> · <a href="qwen-only/decisions.csv">决策核验</a> · '
            '<a href="map/map.json">证据地图</a> · <a href="capture/frames-rgb.json">建图 RGB 索引</a></p>'
            '<p>每条任务包含六次运行。无地图页中的全景图来自模型实际收到的文件。'
            '带地图页附执行复放 RGB。原始 JSON 保留当时的路径，案例页提供包内相对链接。</p>'
            '<h2 id="cases">全部 20 条测试案例</h2><ul>')
    body += "".join(f'<li><a href="cases/{e["id"]}/index.html">{e["id"]}</a> {escape(e["instruction"])}</li>'
                    for e in tasks) + "</ul>"
    page(out/"index.html", "Qwen 独立决策与无地图对照", body)
    write_json(out/"manifest.json", {"scene": split["scene"], "episodes": [e["id"] for e in tasks],
                                    "runs_per_episode": 6, "episode_logs": 120,
                                    "mapless_image_source": "original model input",
                                    "mapped_image_source": "verified front RGB replay"})
    archive_cases(out, archive, [e["id"] for e in tasks])
    print(archive, flush=True)


if __name__ == "__main__":
    main()
