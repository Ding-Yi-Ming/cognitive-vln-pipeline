"""Compare first-choice graph endpoints without executing the proposed walks."""
import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from cognitive_vln.habitat import Habitat
from cognitive_vln.io import file_metadata, read_json, write_json
from cognitive_vln.pipeline.cli import annotation, immutable, task_from
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.landmark_routes import LandmarkIndex
from cognitive_vln.semantic.landmark_weights import ABLATIONS, SINGLE_CHANGES, resolve_weights
from cognitive_vln.semantic.navigation import Live, Motor, Planner
from cognitive_vln.semantic.pilot import selected_episodes
from cognitive_vln.semantic.sol_navigation import setup
from cognitive_vln.worker import ModelWorker


class SharedEncoder:
    """Share identical batches across variants without changing MiniLM padding."""

    def __init__(self, worker):
        self.worker = worker

    @lru_cache(maxsize=32)
    def batch(self, texts):
        return self.worker.call({"texts": list(texts)})

    def call(self, request):
        return self.batch(tuple(request["texts"]))


def plan(sim, task, data, floors, cfg, indices):
    planner = Planner(data, floors, cfg, policy="map_only")
    live = Live(sim, planner, cfg)
    motor = Motor(sim, planner, live, cfg)
    if not motor.reset(task):
        raise ValueError("invalid initial observation")
    start = planner.attach_start(motor.steps[0]["position"], live.local)["node"]
    forward = sim.forward()
    plans = {}
    for name, index in indices.items():
        routes = []
        if start is not None:
            routes, _, _ = index.routes(task.instruction, planner, start, forward, limit=1)
        route = routes[0] if routes else {}
        goal = route.get("goal")
        plans[name] = dict(goal=goal, position=planner.nodes[goal]["position"] if goal else None,
                           edges=route.get("edges", []), matched=route.get("matched", []))
    return plans


def compare(predictions, names):
    result = {}
    for name in names:
        pairs = [(row["orig"], row[name]) for row in predictions]
        result[name] = dict(
            tasks=len(pairs), hits=sum(b["hit"] for a, b in pairs),
            changed_stop=sum(a["goal"] != b["goal"] for a, b in pairs),
            changed_plan=sum(any(a[k] != b[k] for k in ("goal", "edges", "matched")) for a, b in pairs),
            won=sum(b["hit"] and not a["hit"] for a, b in pairs),
            lost=sum(a["hit"] and not b["hit"] for a, b in pairs))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("map", "config", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=ABLATIONS, default=list(SINGLE_CHANGES))
    parser.add_argument("--episode-ids", nargs="+")
    args = parser.parse_args(argv)
    cfg, data, assets, episodes = setup(args)
    episodes = selected_episodes(episodes, args.episode_ids)
    mapping = read_json(Path(data["capture_root"]) / "split.json")["mapping"]
    mapped = {str(e["trajectory_id"]) for e in mapping}
    weights = {name: resolve_weights(name, data["geometry"]) for name in ("orig", *args.variants)}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    floors = [Floor.load(f) for f in data["floor_maps"]]
    predictions = {}
    with ModelWorker(cfg["student"]["model_python"], "text-embed", cfg["embedding"]["weights"],
                     out / "text-embed.log") as worker, \
            Habitat(assets.path, cfg["seed"], cfg["gpu"], sensors=cfg["sensors"]) as sim:
        immutable(out / "run.json", dict(
            policy="ordered_landmark_endpoint_audit", map=str(args.map.resolve()),
            config=str(args.config.resolve()), map_metadata=file_metadata(args.map),
            config_metadata=file_metadata(args.config), encoder=worker.meta,
            episode_ids=[e["id"] for e in episodes],
            weights={k: asdict(v) for k, v in weights.items()}))
        encoder = SharedEncoder(worker)
        indices = {name: LandmarkIndex(data, encoder, weights=w) for name, w in weights.items()}
        for e in episodes:
            predictions[e["id"]] = plan(sim, task_from(e), data, floors, cfg, indices)

        # Reference endpoints enter only after every prediction has been made.
        targets = {str(e["episode_id"]): e["goals"][0]["position"]
                   for e in annotation(cfg["annotation"])["episodes"] if str(e["episode_id"]) in predictions}
        for eid, row in predictions.items():
            for candidate in row.values():
                pos = candidate["position"]
                candidate["hit"] = pos is not None and sim.path(pos, targets[eid])[0] < 3.

    held = [predictions[e["id"]] for e in episodes if str(e["trajectory_id"]) not in mapped]
    summary = dict(all=compare(predictions.values(), weights), excluding_mapping=compare(held, weights))
    write_json(out / "plans.json", predictions)
    write_json(out / "comparison.json", summary)
    for name, row in summary["all"].items():
        print(name, row)


if __name__ == "__main__":
    main()
