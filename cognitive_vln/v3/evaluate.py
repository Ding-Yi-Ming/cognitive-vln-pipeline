"""Compare V2's recorded baseline with two frozen V3 evidence representations."""
import argparse
from collections import Counter
import csv
from math import dist
from pathlib import Path
from statistics import mean

from ..habitat import Habitat
from ..io import file_digest, read_json, write_json
from ..metrics import navigation_metrics
from ..pipeline.cli import annotation, immutable, locked, runtime, scene, task_from, write_jsonl
from ..v2.build import read_traces
from ..v2.evaluate import rank_diagnostics
from ..v2.geometry import Floor
from ..worker import ModelWorker
from .navigation import navigate


RADII=(3.,.75)


def evaluate_trajectory(sim, run, goal, reference):
    steps=run["steps"]
    points={tuple(row["position"]) for row in steps}
    distances={p:sim.path(p,goal)[0] for p in points}
    final=distances[tuple(steps[-1]["position"])]
    start=distances[tuple(steps[0]["position"])]
    minimum=min(distances.values())
    scores={}
    for radius in RADII:
        metrics=navigation_metrics(steps,run["stopped"],start,final,reference,radius)
        metrics.update(osr=int(minimum<radius),wrong_stop=int(run["stopped"] and not metrics["sr"]))
        scores[f"{radius:g}"]=metrics
    return scores


def arrivals(row,tolerance):
    attempts=known=ok=ok_known=0
    for i,decision in enumerate(row["decisions"]):
        option=next((r for r in decision["candidates"] if r["id"]==decision.get("selected_id")),None)
        if not option or len(option["path"])<=1:
            continue
        attempts+=1
        mapped=option["kind"]=="known"
        known+=mapped
        if "action_index_end" in decision:
            position=row["steps"][decision["action_index_end"]]["position"]
        elif i+1<len(row["decisions"]):
            position=row["decisions"][i+1]["position"]
        else:
            position=row["steps"][-1]["position"]
        arrived=(dist(position,option["path"][-1])<=tolerance and
                 dist(position,decision["position"])>.06)
        ok+=arrived
        ok_known+=arrived and mapped
    return {"attempted_movement":attempts,"attempted_known":known,"arrived_movement":ok,"arrived_known":ok_known}


def per_episode(sim,raw,episode,goals,references,cfg):
    eid=episode["id"]
    ref=references[eid]["locations"]
    criterion=evaluate_trajectory(sim,raw,goals[eid]["goals"][0]["position"],ref)
    return {**raw,"episode_id":eid,"instruction":episode["instruction"],"trajectory_id":episode["trajectory_id"],
            "metrics":criterion["3"],"threshold_metrics":criterion,"reference_diagnostics":rank_diagnostics(raw["decisions"],ref),
            "arrivals":arrivals(raw,cfg["evidence"]["arrival_m"])}


def write_table(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, rows):
    by_threshold={}
    prompts=[d["scoring"] for r in rows for d in r["decisions"] if d["scoring"]["mode"]=="qwen_logits"]
    sums=lambda name, field:sum(r[name][field] for r in rows)
    for radius in ("3","0.75"):
        fields=("sr","spl","ne_m","osr","ndtw","sdtw","path_m","wrong_stop","collision_count")
        by_threshold[radius]={field:mean(values) if (values:=[r["threshold_metrics"][radius][field]
                       for r in rows if r["threshold_metrics"][radius][field] is not None]) else None for field in fields}
        by_threshold[radius]["wrong_stop_count"]=sum(r["threshold_metrics"][radius]["wrong_stop"] for r in rows)
    eligibility=sums("reference_diagnostics","eligible_decisions")
    offered=sums("reference_diagnostics","correct_direction_offered")
    selected=sums("reference_diagnostics","correct_direction_selected")
    summary={"episodes":len(rows),"threshold_metrics":by_threshold,
             "candidate_recall":offered/max(1,eligibility),"correct_selection_given_offered":selected/max(1,offered),
             "eligible_decisions":eligibility,"offered_decisions":offered,"selected_decisions":selected,
             "arrivals":{k:sums("arrivals",k) for k in ("attempted_movement","attempted_known","arrived_movement","arrived_known")},
             "total_input_tokens":sums("llm","input_tokens"),"total_model_seconds":sums("llm","compute_seconds"),
             "model_calls":len(prompts),"input_tokens_per_model_decision":mean(x["input_tokens"] for x in prompts) if prompts else 0,
             "seconds_per_model_decision":mean(x["seconds"] for x in prompts) if prompts else 0,
             "gpt_calls":sum(r.get("gpt_calls",0) for r in rows),
             "terminal":dict(Counter(r["terminal"] for r in rows)),
             "resolutions":dict(Counter(d.get("resolution","v2") for r in rows for d in r["decisions"])),
             "replans":sum(d.get("result")=="replan" for r in rows for d in r["decisions"]),
             "execution_failures":dict(Counter(d["result"] for r in rows for d in r["decisions"]
                                               if d["result"] not in {"arrived","stop","replan","budget"}))}
    write_json(out/"summary.json",summary)
    csv_rows=[]
    for r in rows:
        entry={"id":r["episode_id"],"terminal":r["terminal"]}
        for radius,row in r["threshold_metrics"].items():
            entry.update({f"{k}@{radius}m":v for k,v in row.items()})
        csv_rows.append({**entry,**r["reference_diagnostics"],**r["arrivals"],**r["llm"]})
    write_table(out/"metrics.csv",csv_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/v3.json")
    p.add_argument("--map",required=True)
    p.add_argument("--baseline",help="recorded legacy V2 comparison; omit for the new official profile")
    p.add_argument("--output",required=True)
    p.add_argument("--weights", help="Use new Qwen weights for V3 without replaying a V2 baseline")
    p.add_argument("--modes",nargs="+",choices=["baseline","full","compact"],default=None)
    args=p.parse_args()
    args.modes=args.modes or (["baseline","compact","full"] if args.baseline else ["compact","full"])
    if "baseline" in args.modes and not args.baseline:
        p.error("baseline mode requires --baseline")
    if args.weights and "baseline" in args.modes:
        p.error("--weights requires V3-only modes")
    cfg=read_json(args.config)
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    data=read_json(args.map)
    floors=[Floor.load(row) for row in data["floor_maps"]]
    assets=scene(cfg)
    split=read_json(Path(data["capture_root"])/"split.json")
    original=None
    old={}
    if len(split["evaluation"])!=cfg["evaluation_tasks"] or data["source"]["scene_identity"]!=assets.identity():
        raise ValueError("evaluation split or scene differs from frozen map")
    if args.baseline:
        baseline=Path(args.baseline)
        original=read_json(baseline/"run_config.json")
        baseline_settings=original["settings"]
        legacy_rank_settings={"bypass_exact_motion","qwen_weight","logit_clip"}
        baseline_settings["student"]={k:v for k,v in baseline_settings["student"].items() if k not in legacy_rank_settings}
        assert {k:v for k,v in cfg.items() if k!="evidence"}==baseline_settings
        assert split==original["split"]
        assert data["source"]["v2_map_sha256"]==original["map_sha256"]
        if "baseline" in args.modes:
            old={r["episode_id"]:r for r in read_traces(baseline/"student_trajectories.jsonl")}
    else:
        capture_config=read_json(Path(data["capture_root"])/"config.json")
        if capture_config["protocol"]!=cfg.get("protocol") or capture_config["sensors"]!=cfg["sensors"]:
            raise ValueError("evaluation must use the capture's declared official sensor profile")
        audit=data.get("exploration_audit") or {}
        if (not audit.get("ready") or audit.get("reference_used") is not False
                or data["source"].get("uses_reference_geometry") is not False
                or data["source"].get("task_mapping_protocol")!="random_task_local_then_global"
                or audit.get("completion_claim")!="local_then_global_sensor_evidence_only"
                or data["settings"].get("geometry_mode")!="sensor_connected"):
            raise ValueError("standalone official evaluation requires a reference-free frozen map")
    if args.weights:
        cfg["student"]["weights"]=args.weights
    immutable(root/"protocol.json",{"settings":cfg,"source":runtime(),"map_sha256":file_digest(args.map),
                                    "baseline_map_sha256":original["map_sha256"] if original else None,"split":split,"radii_m":list(RADII),
                                    "v3_high_level_selection":"raw_logit_argmax","geometry_mode":data["settings"].get("geometry_mode","sensor_legacy")})
    goals={str(r["episode_id"]):r for r in annotation(cfg["annotation"])["episodes"]}
    references=annotation(cfg["reference"])
    with ModelWorker(cfg["student"]["model_python"],"qwen-rank",cfg["student"]["weights"],root/"worker.log",
                     timeout=180) as worker, Habitat(assets.path,cfg["seed"],cfg["gpu"],sensors=cfg["sensors"]) as sim:
        if args.weights or original is None:
            immutable(root/"model.json", worker.meta)
        else:
            assert worker.meta["file_hashes"]==original["model"]["file_hashes"]
            write_json(root/"model.json",worker.meta)
        for mode in args.modes:
            out=root/mode
            with locked(out):
                rows=[]
                for episode in split["evaluation"]:
                    eid=episode["id"]
                    target=out/"episodes"/f"{eid}.json"
                    if target.is_file():
                        row=read_json(target)
                    else:
                        run=old[eid] if mode=="baseline" else navigate(sim,task_from(episode),data,floors,cfg,worker,mode)
                        row=per_episode(sim,run,episode,goals,references,cfg)
                        if mode=="baseline":
                            assert old[eid]["metrics"]["sr"]==row["metrics"]["sr"]
                        write_json(target,row)
                    rows.append(row)
                    summarize(out,rows)
                    write_jsonl(out/"student_trajectories.jsonl",rows)
                    print(f"{mode:8} {eid} {row['terminal']:24} SR3={row['metrics']['sr']} calls={row['llm']['calls']}",flush=True)


if __name__=="__main__":
    main()
