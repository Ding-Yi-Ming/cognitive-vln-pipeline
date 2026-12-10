#!/usr/bin/env python3
"""Replay archived decision states on a frozen map, not navigation trajectories.

Use real Planner route enumeration, with archived pose and executed history.
No live depth or Qwen re-scoring. Keep historical actions as the immutable
comparison prefix; separately report whether regenerated rule lists agree.
Success labels and sibling terminal poses are consumed ONLY after proposals.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import dist
import multiprocessing as mp
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.reasoning import navigation
from cognitive_vln.reasoning.candidate_ranker import passage_text, query_text
from cognitive_vln.reasoning.candidate_supplement import BlinkSupplement, rank_clauses, supplement_ids, ACTION_LABELS
from replay_candidate_ranker import forward

VARIANTS={"E1_full":("full",.10),"E2_clause_one":("clauses",0.),
          "E3_adaptive":("clauses",.10),"E4_wide":("clauses",.15)}
MOVE={"known","local"}
DATA=FLOORS=MODEL=None


def replay(item):
    row,cfg=item
    planner=navigation.Planner(DATA,FLOORS,cfg,policy="map_only",candidate_supplement=MODEL)
    local=Grid(cfg["mapping"]["cell_m"],cfg["mapping"]["floor_bin_m"],planner.safety)
    attachment=planner.attach_start(row["steps"][0]["position"],local)
    history={"movements":[],"replans":0}
    previous=set(); states=[]
    for d in row["decisions"]:
        t=perf_counter()
        pose=row["steps"][d["action_index_start"]]
        point=planner.planning_position(pose["position"],history)
        base=d["candidates"]
        original=[a["goal"] for a in base]
        chosen=next(a for a in base if a["id"]==d["selected_id"])
        capture={}
        def collect(ranker,pl,current,instruction,h,pool,baseline,previous_supplements):
            # Let the runtime prepare genuine checked route descriptions once.
            # The archive's old options are then used for identical A/B budgets.
            q=query_text(pl,instruction,current,h)
            docs=[passage_text(pl,o) for o in pool]
            nodes=[o["goal"] for o in pool]
            capture.update(query=q,docs=docs,nodes=nodes,
                           endpoints={o["goal"]:o["path"][-1] for o in pool},
                           regenerated=[(o["id"],o["goal"]) for o in baseline])
            return [],{"base_action_count":len(baseline),"supplement_goals":[]}
        with patch.object(navigation,"propose",side_effect=collect):
            _, options, _=planner.options(point,forward(pose["rotation_xyzw"]),local,
                                           row["instruction"],history,previous)
        if not capture:
            raise RuntimeError(f"{row['episode_id']}:{d['index']}: {planner.candidate_ranking}")
        assert [(o["id"],o["goal"]) for o in options]==capture["regenerated"]
        geom_seconds=perf_counter()-t
        cap=max(0,len(ACTION_LABELS)-len(base))
        proposals={}
        for name,(strategy,gap) in VARIANTS.items():
            t=perf_counter()
            clauses=rank_clauses(MODEL,row["instruction"],capture["query"],capture["nodes"],capture["docs"],
                                 gap=gap,strategy=strategy)
            extras=supplement_ids(clauses,original,cap)
            proposals[name]={"extra":extras,"seconds":perf_counter()-t}
        states.append({"episode":row["episode_id"],"index":d["index"],"trajectory":row["trajectory_id"],
            "position":pose["position"],"selected":chosen["goal"],"selected_action":chosen["kind"],
            "base":original,"base_endpoints":{o["goal"]:o["path"][-1] for o in base if o["kind"] in MOVE},
            "regenerated":capture["regenerated"],"archive_rule_match":capture["regenerated"]==[(o["id"],o["goal"]) for o in base],
            "selected_in_regenerated":chosen["goal"] in [g for _,g in capture["regenerated"]],
            "pool_size":len(capture["nodes"]),"geom_seconds":geom_seconds,
            "pool_endpoints":capture["endpoints"],"variants":proposals,
            "sr3":row["threshold_metrics"]["3"]["sr"],"sr075":row["threshold_metrics"]["0.75"]["sr"]})
        if d["result"]=="replan":
            previous.update(o["goal"] for o in base if o["kind"] in MOVE)
            history["replans"]+=1
            history["movements"].append({"result":"requested_replan","nodes":[],"regions":[],"events":[],"target":"REPLAN","moved_m":0.})
        elif d.get("executed"):
            receipt=d["executed"]
            history["movements"].append(receipt)
            if d["result"] not in {"arrived","target_observed","budget","invalid_observation"} and chosen["kind"] in MOVE:
                if all(e in planner.edges for e in chosen["edges"]):
                    planner.block(chosen,row["steps"][d["action_index_end"]]["position"])
            if receipt["moved_m"]>.24:
                previous.clear()
    return states


def summarize(states,episodes):
    siblings=defaultdict(list)
    for r in episodes:
        if r["threshold_metrics"]["0.75"]["sr"]:
            siblings[r["trajectory_id"]].append(r["steps"][-1]["position"])
    # Only independently observed accurate terminal positions, not actual GT.
    # Restrict to wrong STOP states of SR3 failures, away from all such endpoints.
    wrong_stop=[s for s in states if s["selected_action"]=="stop" and not s["sr3"] and
                siblings[s["trajectory"]] and min(dist(s["position"],p) for p in siblings[s["trajectory"]])>1.]
    failed_first=[s for s in states if s["index"]==0 and not s["sr3"] and siblings[s["trajectory"]]]
    def covered(s,ids,radius=1.):
        endpoints={**s["pool_endpoints"],**s["base_endpoints"]}
        return any(dist(endpoints[n],p)<=radius for n in ids if n in endpoints for p in siblings[s["trajectory"]])
    good=[s for s in states if s["sr3"]]
    good_moves=[s for s in good if s["selected_action"] in MOVE]
    output={"episodes":len(episodes),"decisions":len(states),"successful_decisions":len(good),
            "successful_movements":len(good_moves),"reconstructed_rule_exact":sum(s["archive_rule_match"] for s in states),
            "historical_successful_actions_in_regenerated":sum(s["selected_in_regenerated"] for s in good),
            "mean_pool":mean(s["pool_size"] for s in states),"mean_geometry_seconds":mean(s["geom_seconds"] for s in states),
            "failed_episode_first_with_precise_sibling":len(failed_first),
            "failed_stop_with_precise_sibling":len(wrong_stop),"variants":{}}
    for name in ["E0_rules",*VARIANTS]:
        def extras(s): return s["variants"].get(name,{}).get("extra",[])
        def moves(s): return [*s["base_endpoints"],*extras(s)]
        output["variants"][name]={"mean_moves":mean(len(moves(s)) for s in states),
          "mean_moves_initial":mean(len(moves(s)) for s in states if s["index"]==0),
          "mean_moves_stop":mean(len(moves(s)) for s in states if s["selected_action"]=="stop"),
          "additional_counts":dict(sorted(Counter(len(extras(s)) for s in states).items())),
          "all_historical_actions_retained":sum(len(set(s["base"]+extras(s)))==len(s["base"])+len(extras(s)) for s in states),
          "successful_move_retained":sum(s["selected"] in moves(s) for s in good_moves),
          "failed_first_near_precise_sibling":sum(covered(s,moves(s)) for s in failed_first),
          "failed_stop_near_precise_sibling":sum(covered(s,moves(s)) for s in wrong_stop),
          "failed_stop_newly_covered":[s["episode"] for s in wrong_stop if covered(s,moves(s)) and not covered(s,s["base_endpoints"])],
          "mean_score_ms":1000*mean(s["variants"].get(name,{}).get("seconds",0.) for s in states)}
    return output


def main():
    global DATA,FLOORS,MODEL
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True);p.add_argument("--model-dir",required=True)
    p.add_argument("--output",required=True);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--episodes",nargs="+")
    a=p.parse_args()
    with ZipFile(a.archive) as z:
        raw=z.read("map/map.json");digest=sha256(raw).hexdigest();DATA=json.loads(raw);del raw
        configs={};items=[]
        for n in sorted(n for n in z.namelist() if "/compact/episodes/" in n and n.endswith(".json")):
            if a.episodes and Path(n).stem not in a.episodes:continue
            prefix=n.split("/compact/episodes/")[0]
            if prefix not in configs:
                protocol=json.loads(z.read(prefix+"/protocol.json"))
                if protocol["map_sha256"]!=digest:raise ValueError("map hash mismatch")
                configs[prefix]=protocol["settings"]
            items.append((json.loads(z.read(n)),configs[prefix]))
    FLOORS=[Floor.load(f) for f in DATA["floor_maps"]];MODEL=BlinkSupplement(a.model_dir)
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    states=[]
    def save():
        result={"scope":"fixed archived decision states; no live depth or closed-loop SR","map_sha256":digest,
                "model":MODEL.meta,"completed_episodes":len({s["episode"] for s in states}),
                "metrics":summarize(states,[r for r,c in items]),"states":states}
        temp=output.with_suffix(".part");temp.write_text(json.dumps(result));temp.replace(output)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("fork")) as executor:
        for i,rows in enumerate(executor.map(replay,items,chunksize=1),1):
            states.extend(rows)
            print(i,"/",len(items),rows[0]["episode"],"states",len(states),flush=True)
            if i%10==0:save()
    save();print(json.dumps(summarize(states,[r for r,c in items]),indent=2),flush=True)


if __name__=="__main__":main()
