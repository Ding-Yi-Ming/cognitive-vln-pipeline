#!/usr/bin/env python3
"""Offline initial-pose candidate A/B, not a closed-loop navigation evaluation.

Reconstructs the frozen graph and initial pose using an existing evaluation zip.
No current depth, simulator, Qwen, reference paths or ground truth are consumed
by either candidate generator. Historical successful selections are diagnostics
only, not training labels or a candidate-recall ground truth.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.reasoning.candidate_ranker import EttinRanker
from cognitive_vln.reasoning.candidate_supplement import BlinkSupplement
from cognitive_vln.reasoning.navigation import Planner


def forward(rotation):
    axis = np.asarray(rotation[:3]); w = rotation[3]
    f = np.array([0., 0., -1.])
    return f + 2 * np.cross(axis, np.cross(axis, f) + w * f)


def run(data, floors, cfg, row, ranker, *, supplement=None):
    planner = Planner(data, floors, cfg, policy="map_only", candidate_ranker=ranker, candidate_supplement=supplement)
    local = Grid(cfg["mapping"]["cell_m"], cfg["mapping"]["floor_bin_m"], planner.safety)
    pose = row["steps"][0]; p = pose["position"]
    planner.attach_start(p, local)
    if planner.start_attachment["kind"] == "unattached":
        return None, None, 0.
    history = {"movements": [], "replans": 0}
    start = perf_counter()
    _, options, _ = planner.options(planner.planning_position(p, history), forward(pose["rotation_xyzw"]), local,
                                    row["instruction"], history, set())
    return [o["goal"] for o in options if o["kind"] in {"known", "local"}], planner.candidate_ranking, perf_counter()-start


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True)
    p.add_argument("--model-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--episodes",nargs="+")
    p.add_argument("--supplement",action="store_true",help="Run additive Blink instead of Ettin replacement")
    args=p.parse_args()
    ranker=BlinkSupplement(args.model_dir) if args.supplement else EttinRanker(args.model_dir)
    results=[]
    with ZipFile(args.archive) as z:
        data=json.loads(z.read("map/map.json"))
        floors=[Floor.load(f) for f in data["floor_maps"]]
        cfg_by_split={}
        names=sorted(n for n in z.namelist() if "/compact/episodes/" in n and n.endswith(".json"))
        for name in names:
            eid=Path(name).stem
            if args.episodes and eid not in args.episodes: continue
            row=json.loads(z.read(name)); split=name.split("/compact/episodes/")[0]
            if not row["decisions"]: continue
            if split not in cfg_by_split:
                cfg_by_split[split]=json.loads(z.read(split+"/protocol.json"))["settings"]
            cfg=cfg_by_split[split]
            old,_,old_seconds=run(data,floors,cfg,row,None)
            new,ranking,new_seconds=run(data,floors,cfg,row,None if args.supplement else ranker,
                                       supplement=ranker if args.supplement else None)
            if args.supplement and old is not None:
                if ranking.get("error") or not set(old)<=set(new):
                    raise RuntimeError(f"supplement replay failed on {eid}: {ranking}")
            first=row["decisions"][0]; chosen=next((c for c in first["candidates"] if c["id"]==first.get("selected_id")),None)
            result={"episode":eid,"instruction":row["instruction"],"historical_success_3m":row["metrics"]["sr"],
                    "historical_first_movement":chosen["goal"] if chosen and chosen["kind"] in {"known","local"} else None,
                    "historical": [c["goal"] for c in first["candidates"] if c["kind"] in {"known","local"}],
                    "rules":old,"learned":new,"rules_seconds":old_seconds,"learned_seconds":new_seconds,"ranking":ranking}
            results.append(result)
            print(eid, "old", old, "new", new, "seconds", round(new_seconds,2), flush=True)
            Path(args.output).parent.mkdir(parents=True,exist_ok=True)
            Path(args.output).write_text(json.dumps({"model":ranker.meta,"scope":"frozen-map initial-pose only; no live depth or closed loop", "episodes":results},indent=2))


if __name__=="__main__": main()
