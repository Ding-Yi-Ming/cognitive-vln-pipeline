#!/usr/bin/env python3
"""Replay compact selection from archived Blink scores, on any frozen map.

Diagnostic only: reconstruct checked paths without live depth, reuse recorded
eligible scores (not full encoder tensors), and keep archived baseline options
exactly. References/metrics are used only after selection to measure historical
action retention. No Qwen inference, official goals or closed-loop SR.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3 import navigation
from cognitive_vln.v3.blink_recall import _records, select_unified_goals
from cognitive_vln.v3.candidate_supplement import ACTION_LABELS, BLINK_TARGET_ACTIONS, BLINK_MAX_ADDITIONS
from replay_candidate_ranker import forward

DATA = FLOORS = REFERENCES = None
MOVE = {"known", "local"}


def archive(path, digest):
    episodes, configs = {}, {}
    with ZipFile(path) as z:
        for n in z.namelist():
            if "/compact/episodes/" not in "/" + n or not n.endswith(".json"):
                continue
            prefix = n.split("/compact/episodes/")[0]
            if prefix not in configs:
                protocol = json.loads(z.read(prefix + "/protocol.json"))
                if protocol["map_sha256"] != digest:
                    raise ValueError(f"map hash mismatch: {path}")
                configs[prefix] = protocol["settings"]
            r = json.loads(z.read(n))
            eid = str(r["episode_id"])
            if eid in episodes:
                raise ValueError(f"duplicate task {eid}")
            episodes[eid] = (r, configs[prefix])
    if not episodes:
        raise ValueError(f"no compact episodes: {path}")
    return episodes


def chosen(d):
    return next(o for o in d["candidates"] if o["id"] == d["selected_id"])


def state_key(d):
    return (tuple(d["position"]), json.dumps(d["decision_input"]["history"], sort_keys=True))


def replay(item):
    eid, (episode, cfg) = item
    planner = navigation.Planner(DATA, FLOORS, cfg, policy="map_only", candidate_supplement=object())
    local = Grid(cfg["mapping"]["cell_m"], cfg["mapping"]["floor_bin_m"], planner.safety)
    planner.attach_start(episode["steps"][0]["position"], local)
    history = {"movements": [], "replans": 0}
    previous, supplement_previous = set(), set()
    out = []
    for d in episode["decisions"]:
        rank = d["candidate_ranking"]
        atomic = rank["atomic_recall"]
        if atomic.get("status") != "ok":
            raise ValueError(f"no successful atomic score log for {eid}:{d['index']}")
        base = [o for o in d["candidates"] if o["goal"] in rank["base_goals"]]
        base.sort(key=lambda o: rank["base_goals"].index(o["goal"]))
        base_names = {o["goal"] for o in base}
        offered = {o["goal"]:o for o in d["candidates"] if o["kind"] in MOVE}
        pose = episode["steps"][d["action_index_start"]]
        point = planner.planning_position(pose["position"], history)
        cap = max(0, len(ACTION_LABELS)-len(base))
        count = max(0, min(cap, BLINK_TARGET_ACTIONS-len(base), BLINK_MAX_ADDITIONS))
        if supplement_previous:
            count = min(cap, BLINK_MAX_ADDITIONS)
        reserve = int(len(base)<=BLINK_TARGET_ACTIONS and count<min(cap,BLINK_MAX_ADDITIONS))
        result = {}
        def collect(ranker, pl, current, instruction, h, pool, baseline, prior):
            checked = {o["goal"]:o for o in pool}
            regenerated = {o["goal"] for o in baseline}
            # Keep actual archived options if an offline start attachment or
            # absence of live depth changes which routes get reconstructed.
            checked.update({g:o for g,o in offered.items() if g not in checked})
            checked_pool = list(checked.values())
            pl.target_retrieval = d["target_retrieval"]
            records = _records(pl, checked_pool)[1]
            rows = []
            for row in atomic["clauses"]:
                facts = row["eligible"]+row["matched_objects"]
                scores = {(f["channel"],f["label"]):f["score"] for f in facts}
                matches = [{**f,"score":scores[f["channel"],f["label"]]} for f in records
                           if (f["channel"],f["label"]) in scores]
                matches.extend(f for f in facts if f["goal"] in checked and f not in matches)
                rows.append({**row,"matches":matches})
            additions, audit = select_unified_goals(pl,current,instruction,h,checked_pool,base,
                rank["clauses"],rows,count,supplement_previous,gap=rank["gap"],reserve=reserve)
            goals = audit["ordered_move_goals"]+[o["goal"] for o in base if o["kind"] not in MOVE]
            result.update(episode=eid,index=d["index"],old_count=len(d["candidates"]),new_count=len(goals),
                          base_regenerated=set(rank["base_goals"])==regenerated,
                          base_preserved=base_names<=set(goals),goals=goals,additions=additions)
            # Evaluate reference actions only after the proposal is finalized.
            pairs = []
            for name, reference in REFERENCES.items():
                old = reference.get(eid)
                if old is None or not old[0]["threshold_metrics"]["3"]["sr"]:
                    continue
                for state in old[0]["decisions"]:
                    if state_key(state)!=state_key(d):
                        continue
                    target = chosen(state)
                    if target["kind"] in MOVE:
                        g=target["goal"]
                        pairs.append({"reference":name,"goal":g,"old_rank":next(i+1 for i,o in enumerate(state["candidates"]) if o["goal"]==g),
                                      "new_rank":goals.index(g)+1 if g in goals else None})
                    break
            result["references"]=pairs
            return [], {"base_action_count":len(baseline),"supplement_goals":[]}
        with patch.object(navigation,"propose",side_effect=collect):
            planner.options(point,forward(pose["rotation_xyzw"]),local,episode["instruction"],history,
                            previous,supplement_previous_options=supplement_previous)
        if not result:
            raise RuntimeError(f"replay error {eid}:{d['index']}: {planner.candidate_ranking}")
        out.append(result)
        if d["result"]=="replan":
            previous.update(o["goal"] for o in base if o["kind"] in MOVE)
            supplement_previous.update(g for g in offered if g not in base_names)
            history["replans"]+=1
            history["movements"].append({"result":"requested_replan","nodes":[],"regions":[],"events":[],
                                         "target":"REPLAN","moved_m":0.})
        elif d.get("executed"):
            receipt=d["executed"]
            history["movements"].append(receipt)
            if receipt["moved_m"]>.24:
                previous.clear()
                supplement_previous.clear()
    return out


def main():
    global DATA,FLOORS,REFERENCES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True)
    p.add_argument("--map",required=True)
    p.add_argument("--reference",action="append",default=[],help="Optional independent prior evaluation ZIP; repeatable")
    p.add_argument("--output",required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    raw=Path(a.map).read_bytes()
    digest=sha256(raw).hexdigest()
    DATA=json.loads(raw)
    del raw
    FLOORS=[Floor.load(f) for f in DATA["floor_maps"]]
    episodes=archive(a.archive,digest)
    REFERENCES={str(path):archive(path,digest) for path in [a.archive,*a.reference]}
    states=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("fork")) as ex:
        for i,rows in enumerate(ex.map(replay,episodes.items(),chunksize=1),1):
            states.extend(rows)
            print(f"{i}/{len(episodes)} tasks, {len(states)} states",flush=True)
    refs={}
    for path in REFERENCES:
        pairs=[r for s in states for r in s["references"] if r["reference"]==path]
        retained=[r for r in pairs if r["new_rank"] is not None]
        refs[path]={"paired_successful_moves":len(pairs),"retained":len(retained),
                    "mean_old_rank_retained":mean(r["old_rank"] for r in retained) if retained else None,
                    "mean_new_rank_retained":mean(r["new_rank"] for r in retained) if retained else None}
    report={"scope":"archived scores; reconstructed geometry; no Qwen or closed-loop SR",
            "map_sha256":digest,"decisions":len(states),"base_preserved":sum(s["base_preserved"] for s in states),
            "base_regenerated":sum(s["base_regenerated"] for s in states),
            "mean_old_count":mean(s["old_count"] for s in states),
            "mean_new_count":mean(s["new_count"] for s in states),"references":refs,"states":states}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="states"},indent=2))


if __name__=="__main__":
    main()
