"""Separate RxR-English evaluation. Goals are read only by the Habitat scorer."""

import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from cognitive_vln.map_policy.config import read, write

POOL = Path("runs/v3_research/c8-j2-rxr-en")
SPLIT = "rxr_en_val_unseen"
SIZE = 3669
RAW = Path(
    "runs/vln_paper_data/simplevln/official/eval/data/vln_data/eval_data/rxr/val_unseen"
)


def input_pool(c):
    if "surface_protocol" in c["data"]:
        return Path(c["data"]["rxr_inputs"])
    return POOL


def validate(c, net, maps, evaluator, epoch, dest):
    import torch

    from cognitive_vln.map_policy.rollout import Start
    from cognitive_vln.static_map.common import load

    pool = input_pool(c)
    rows = read(pool / "inputs.json")
    meta = read(pool / "data/words/metadata.json")
    if (
        set(rows) != maps.unseen
        or set(rows) & maps.allowed
        or meta["count"] != SIZE
        or meta["weights"]
        != read(Path(c["run"]) / "data/words/metadata.json")["weights"]
        or c["navigation"]["success_m"] != 3
        or evaluator.roster.max_moves != 117
    ):
        raise ValueError("Unexpected RxR evaluation setup")
    dest.mkdir(exist_ok=False)
    net.eval()
    with torch.no_grad():
        for scene, episodes in sorted(rows.items()):
            words = load(pool / "data/words" / f"{SPLIT}-{scene}.pt")
            starts = []
            for row in episodes:
                text, x = words[row["id"]]
                if (
                    set(row) != {"id", "text", "node", "orientation"}
                    or text != row["text"]
                ):
                    raise ValueError(
                        "RxR inference must use only the verified start and instruction"
                    )
                starts.append(Start(row["id"], row["node"], row["orientation"], x))
            graph = evaluator.graphs[scene]
            memory = evaluator.encode(net, maps, scene)
            parts = [starts[:1], starts[1:32]] + [
                starts[i : i + 32] for i in range(32, len(starts), 32)
            ]
            with gzip.open(dest / (scene + ".jsonl.gz"), "wt", compresslevel=2) as f:
                for part in parts:
                    if not part:
                        continue
                    for start, run in zip(
                        part,
                        evaluator.rollout(net, memory, graph, part, 117),
                        strict=True,
                    ):
                        if (
                            run["episode"] != start.eid
                            or (not run["nodes"]) != (start.node is None)
                            or run["nodes"]
                            and run["nodes"][0] != graph.ids[start.node]
                        ):
                            raise ValueError("Incorrect rollout start")
                        print(
                            json.dumps(
                                dict(scene=scene, **run),
                                allow_nan=False,
                                separators=(",", ":"),
                            ),
                            file=f,
                        )
            print("RxR validation", epoch, scene, len(starts))
    subprocess.run(
        [
            c["data"]["simulator"],
            str(Path(__file__).resolve()),
            str(dest),
            str(Path(c["run"]) / "data/config.json"),
        ],
        env={**os.environ, "PYTHONPATH": str(Path.cwd())},
        check=True,
    )
    return read(dest / "result.json")


def measure(dest, cfg):
    from cognitive_vln.map_policy.ce_data import group_episodes
    from cognitive_vln.map_policy.geometry_graph import Surface
    from cognitive_vln.map_policy.scoring import score

    def raw(name):
        with gzip.open(RAW / f"val_unseen_guide_{name}.json.gz", "rt") as f:
            return json.load(f)

    groups = group_episodes(raw("en")["episodes"], raw("gt"), SPLIT)
    info = read(input_pool(cfg) / "audit.json")["entries"]
    rows = {}
    statuses = Counter()
    for scene, eps in sorted(groups.items()):
        surface = Surface(cfg, eps[0]["asset"])
        pending = {e["id"]: e for e in eps}
        with gzip.open(dest / (scene + ".jsonl.gz"), "rt") as f:
            for r in map(json.loads, f):
                eid = r["episode"]
                e = pending.pop(eid)
                if (
                    eid in rows
                    or r["scene"] != scene
                    or scene != info[eid]["scene"]
                    or len(r["nodes"]) > 118
                    or r["status"] not in ("NO_ATTACHMENT", "STOP", "MOVE_LIMIT")
                ):
                    raise ValueError("Invalid RxR trajectory")
                if cfg.get("policy", {}).get("actions") == "execute_departure_plan":
                    from keypoint_plan_audit import verify_plan
                    verify_plan(r)
                else:
                    for d in r["decisions"]:
                        v = [d["stop_logit"], *d["move_logits"]]
                        i = v.index(max(v))
                        action = ("GO_TO", d["candidates"][i - 1]) if i else ("STOP", None)
                        if len(v) != len(d["candidates"]) + 1 or action != (
                            d["decision"],
                            d["selected"],
                        ):
                            raise ValueError("Execution differs from action scores")
                m = score(surface, e, r, cfg["navigation"]["success_m"])
                if (
                    m["success"]
                    != (r["status"] == "STOP" and m["ne"] is not None and m["ne"] < 3)
                    or m["unattached"] == info[eid]["attached"]
                    or m["success"]
                    and not info[eid]["reachable"]
                ):
                    raise ValueError("Inconsistent RxR score")
                rows[eid] = m
                statuses[r["status"]] += 1
        if pending:
            raise ValueError("Missing episode")
    if rows.keys() != info.keys() or len(rows) != SIZE or len(groups) != 11:
        raise ValueError("Incomplete RxR-English validation")
    counts = {
        k: sum(int(r[k]) for r in rows.values())
        for k in ("success", "never_entered", "missed", "unattached", "entered")
    }
    result = dict(
        n=SIZE,
        counts=counts,
        sr=counts["success"] / SIZE,
        **{k: sum(r[k] for r in rows.values()) / SIZE for k in ("spl", "ndtw")},
    )
    write(dest / "metrics.json", rows)
    write(
        dest / "result.json",
        {"split": SPLIT, "all": result, "statuses": dict(statuses)},
    )
    print("RxR validation", result)


if __name__ == "__main__":
    measure(Path(sys.argv[1]), read(Path(sys.argv[2])))
