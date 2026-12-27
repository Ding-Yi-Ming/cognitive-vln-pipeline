"""Post-hoc paired R2R analysis on saved trajectories. Never imported by training."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import torch


def read_runs(folder, reference):
    with gzip.open(folder / "trajectories.jsonl.gz", "rt") as stream:
        runs = {}
        for item in map(json.loads, stream):
            eid = item["episode"]
            if eid in runs or reference[eid][0] != item["scene"]:
                raise ValueError("Duplicate or mismatched scene and instruction")
            runs[eid] = item
    summary = json.loads((folder / "rollout.json").read_text())
    if (runs.keys() != reference.keys() or
            sum(x["metrics"]["success"] for x in runs.values()) != round(summary["success"]*len(runs))):
        raise ValueError("Saved trajectories and formal evaluation disagree")
    return runs, {k: summary[k] for k in ("success", "spl", "ndtw")}


def classify(current, before, stops):
    won, prior = current["metrics"]["success"], before["metrics"]["success"]
    if current["scene"] != before["scene"] or current["nodes"][:1] != before["nodes"][:1]:
        raise ValueError("Cannot compare different maps or starting poses")
    category = ("kept" if prior else "gained") if won else ("lost" if prior else "both_failed")
    nodes, decisions = current["nodes"], current["decisions"]
    stats = Counter(n=1, success=int(won))
    stats[category] += 1
    if not nodes:
        if won or decisions:
            raise ValueError("Unexpected action at an unattached start")
        stats["unattached"] += 1
        return stats, {"transition":category,"failure":"unattached"}
    if (current["status"] == "STOP" and nodes[-1] in stops) != won:
        raise ValueError("Stored stop neighborhood disagrees with official success")
    seen = any(u in stops for u in nodes)
    chance = any(d["node"] in stops for d in decisions)
    failure = None
    if not won:
        failure = "decision_in_range" if chance else "passed_between_decisions" if seen else "never_entered"
        stats[failure] += 1
    rank = "unrecorded"
    if "goal_top5" in decisions[0]:
        goals = decisions[0]["goal_top5"]
        rank = "first" if goals and goals[0] in stops else "second_to_fifth" if stops.intersection(goals) else "absent"
        stats["goal_"+rank] += 1
        if not won:
            stats["failed_goal_"+rank] += 1
        if rank == "first" and not stops.intersection(decisions[-1]["goal_top5"][:1]):
            stats["goal_drift"] += 1
    other = before["nodes"]
    divergence = next((i for i,(a,b) in enumerate(zip(nodes,other)) if a != b), None)
    if divergence is None and len(nodes)!=len(other):
        divergence = min(len(nodes),len(other))
    stats["immediate_return"] += int(any(a==b for a,b in zip(nodes,nodes[2:])))
    stats["moves"] += sum(d["decision"]=="GO_TO" for d in decisions)
    stats["moved_edges"] += len(nodes)-1
    stats["paths_changed"] += int(divergence is not None)
    return stats, dict(transition=category, failure=failure, first_goal=rank,
                       first_changed_physical_step=divergence, scene=current["scene"])


def review(current, previous, labels, graphs):
    data = json.loads(labels.read_text())
    reference = data["records"]
    if data["split"]!="val_unseen" or len(reference)!=1839:
        raise ValueError("Expected the complete R2R unseen split")
    now, score = read_runs(current, reference)
    old, baseline = read_runs(previous, reference)
    groups = defaultdict(Counter)
    scenes, examples = {}, {}
    for eid, (scene, rows) in reference.items():
        if scene not in scenes:
            scenes[scene]=torch.load(graphs/(scene+".pt"), map_location="cpu", weights_only=True)["ids"]
        valid = {scenes[scene][i] for i in rows}
        stats, sample = classify(now[eid],old[eid],valid)
        groups["all"].update(stats)
        groups[scene].update(stats)
        examples[eid] = sample
    totals=groups["all"]
    if totals["success"]-round(baseline["success"]*1839)!=totals["gained"]-totals["lost"]:
        raise ValueError("Paired outcome mismatch")
    return dict(score=score,baseline=baseline,groups=groups,examples=examples)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("current","previous","labels","graphs"):
        parser.add_argument(name,type=Path)
    print(json.dumps(review(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
