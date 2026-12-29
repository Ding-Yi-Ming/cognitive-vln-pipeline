"""Evaluate one full diffusion checkpoint on the complete surface export."""

import argparse
import gzip
import json
from pathlib import Path

import torch
import train_joint_endpoints as joint
from keypoint_plan_audit import verify_plan


def check_starts(path, split, starts):
    seen = set()
    files = list(path.glob("*.jsonl.gz"))
    for file in files:
        with gzip.open(file, "rt") as stream:
            for r in map(json.loads, stream):
                key = r["episode"]
                if (
                    key in seen
                    or key not in starts
                    or not r["nodes"]
                    or (r["scene"], r["nodes"][0]) != starts[key]
                ):
                    raise ValueError(f"Invalid actual departure {split}/{key}")
                verify_plan(r)
                seen.add(key)
    if seen != starts.keys():
        raise ValueError(f"Incomplete {split}")
    return len(seen)


def index_starts(graphs, rows):
    result = {}
    for scene, key, node in rows:
        if node not in graphs[scene].links or key in result:
            raise ValueError(f"Missing or repeated departure {scene}/{key}")
        result[key] = (scene, graphs[scene].ids[node])
    return result


def evaluate(folder, reference, checkpoint, dest, *, connected=False):
    t = joint.t
    evaluation = t.PlanEvaluation
    if connected:
        from keypoint_component import ComponentEvaluation

        evaluation = ComponentEvaluation
    rx = t.k.c8_rxr_validation
    c = t.read(folder / "data/config.json")
    if Path(c["run"]) != folder or not c["data"].get("surface_protocol"):
        raise ValueError("Expected the verified complete surface inputs")
    info = t.read(reference / "english.json")
    t.k.seed_all(t.k.SEED)
    torch.cuda.set_per_process_memory_fraction(0.22)
    dest.mkdir(parents=True)
    maps = t.KeypointMaps(c, info, "cuda").requires_grad_(False)
    model = joint.JointPolicy(c).cuda()
    tokenizer, model.lower, model.tail = t.split_encoder(Path(c["data"]["text_root"]))
    model.lower.requires_grad_(True)
    model.map_encoder = maps.model
    model.critic = joint.ranking.EndpointCritic(c["model"], t.WIDTHS["endpoint"]).cuda()
    model.bank = t.InstructionBank()
    for label, rows in t.raw_inputs(c, info, {}, []):
        if rows:
            print(
                label, model.bank.fill(dest, rows, tokenizer, model.lower, model.tail)
            )
    state = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    tag = state["tag"]
    epoch = int(tag.split("-")[1])
    review = any(k.startswith("critic.review.") for k in state["weights"])
    if review:
        model.critic.review = joint.replan.Review(c["model"]["hidden_dim"]).cuda()
    model.load_state_dict(state["weights"], strict=True)
    model.eval().requires_grad_(False)
    del state
    report = {
        "reference": str(reference),
        "checkpoint": t.file_info(checkpoint),
        "tag": tag,
        "review": review,
        "surface_protocol": c["data"]["surface_protocol"],
        "input_scope": "start_reachable" if connected else "whole_building",
    }
    for split, name in (("val_unseen", "r2r"), ("val_seen", "val_seen")):
        t.exit_if_paused(dest)
        ev = evaluation(c, "cuda", split=split, memories=maps.memories)
        ev.decision = "rank_diffusion_routes_at_departure_then_follow_one_to_stop"
        starts = index_starts(
            ev.graphs,
            (
                (sc, s.eid, s.node)
                for sc, batch in ev.roster.scenes.items()
                for s in batch
            ),
        )
        result = ev.run(model, maps, epoch, dest / name)
        n = check_starts(dest / name, split, starts)
        report[name] = result["counts"]
        print("Checked", split, n, report[name], flush=True)
        if name == "r2r":
            unseen = ev
    t.exit_if_paused(dest)
    rows = t.read(rx.input_pool(c) / "inputs.json")
    starts = index_starts(
        unseen.graphs, ((sc, r["id"], r["node"]) for sc, rs in rows.items() for r in rs)
    )
    result = rx.validate(c, model, maps, unseen, epoch, dest / "rxr-en")
    n = check_starts(dest / "rxr-en", "rxr-en", starts)
    report["rxr-en"] = result["all"]["counts"]
    print("Checked", rx.SPLIT, n, report["rxr-en"], flush=True)
    t.write(dest / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "reference", "checkpoint", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--connected", action="store_true", help="Only encode the start-reachable map"
    )
    a = p.parse_args()
    evaluate(
        a.folder.resolve(),
        a.reference.resolve(),
        a.checkpoint.resolve(),
        a.dest.resolve(),
        connected=a.connected,
    )
