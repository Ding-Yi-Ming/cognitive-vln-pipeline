"""Evaluate Qwen on every remaining route group using one frozen V2 scene map."""
import argparse
import csv
import json
from math import dist
from pathlib import Path
from statistics import mean

from ..habitat import Habitat
from ..io import file_digest, read_json, write_json
from ..pipeline.cli import annotation, immutable, locked, runtime, scene, score_episode, task_from, write_jsonl
from ..worker import ModelWorker
from .build import load_map, read_traces
from .navigation import navigate


def rank_diagnostics(decisions,reference):
    index=0
    seen=offered=picked=0
    for log in decisions:
        pos=log["position"]
        index=min(range(index,len(reference)),key=lambda i:dist(pos,reference[i]))
        if index==len(reference)-1:
            continue
        target=next((p for p in reference[index+1:] if dist(p,reference[index])>=.50),reference[-1])
        separation=dist(pos,target)
        if not .24<=separation<=2.:
            continue
        seen+=1
        progressing=[c["id"] for c in log["candidates"] if len(c["path"])>1 and
                     separation-min(dist(p,target) for p in c["path"][1:])>=min(.24,separation/2)]
        offered+=bool(progressing)
        picked+=log["selected_id"] in progressing
    return {"eligible_decisions":seen,"correct_direction_offered":offered,"correct_direction_selected":picked}


def bound_coverage(reference,floors):
    return mean(any(abs(p[1]-f.y)<.48 and f.contains(f.index(p),f.free) for f in floors) for p in reference)


def summarize(root,rows):
    table=[]
    for r in rows:
        d=r["information"]
        table.append({"episode_id":r["episode_id"],"terminal":r["terminal"],"gpt_calls":r["gpt_calls"],
                      **r["metrics"],"map_reference_coverage":r["map_reference_coverage"],
                      "decision_count":len(r["decisions"]),**r["llm"],
                      "original_events":d["original_events"],"retained_events":d["retained_events"],
                      "protected_events":d["protected_events"],"retained_protected_events":d["retained_protected_events"],
                      **r["reference_diagnostics"]})
    if not table:
        return
    with (root/"metrics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    summary={"episodes":len(table),"wrong_stop_rate":mean(t["stop_count"] and not t["sr"] for t in table),
             "gpt_calls":sum(row["gpt_calls"] for row in table)}
    for k in ("sr","spl","ne_m","osr","ndtw","sdtw","collision_count","map_reference_coverage","candidate_recall",
              "input_tokens","compute_seconds","calls","decision_count"):
        array=[t[k] for t in table if t[k] is not None]
        summary[k]=mean(array) if array else None
    total=lambda k:sum(t[k] for t in table)
    summary.update(total_qwen_calls=total("calls"),total_input_tokens=total("input_tokens"),
                   total_qwen_seconds=total("compute_seconds"),token_per_model_call=total("input_tokens")/max(1,total("calls")),
                   mean_candidates=mean(len(d["candidates"]) for r in rows for d in r["decisions"]),
                   retained_event_fraction=total("retained_events")/max(1,total("original_events")),
                   protected_events_retained=total("retained_protected_events"),
                   protected_events_total=total("protected_events"),
                   reference_aligned_selected_given_offered=total("correct_direction_selected")/max(1,total("correct_direction_offered")))
    write_json(root/"summary.json",summary)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",default="configs/v2.json")
    ap.add_argument("--map",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    root=Path(args.output).resolve()
    cfg=read_json(args.config)
    data,floors=load_map(args.map)
    cap=Path(data["capture_root"])
    split=read_json(cap/"split.json")
    assets=scene(cfg)
    if assets.identity()!=data["source"]["scene_identity"] or split["scene"]!=cfg["scene"]:
        raise ValueError("frozen map and evaluation scene differ")
    official={str(r["episode_id"]):r for r in annotation(cfg["annotation"])["episodes"]}
    references=annotation(cfg["reference"])
    datahash=file_digest(args.map)
    with locked(root), ModelWorker(cfg["student"]["model_python"],"qwen-rank",
                                    cfg["student"]["weights"],root/"qwen.log") as worker:
        meta={k:v for k,v in worker.meta.items() if k!="weights_allocated_mib"}
        immutable(root/"run_config.json",{"source":runtime(),"settings":cfg,"map_sha256":datahash,"model":meta,
                                         "split":split,"evidence_mode":"dynamic"})
        rows=[]
        with Habitat(assets.path,cfg["seed"],cfg["gpu"],sensors=cfg["sensors"]) as sim:
            for ep in split["evaluation"]:
                ident=ep["id"]
                target=root/"episodes"/f"{ident}.json"
                if target.is_file():
                    row=read_json(target)
                else:
                    row=navigate(sim,task_from(ep),data,floors,cfg,worker)
                    row.update(episode_id=ident,trajectory_id=ep["trajectory_id"],instruction=ep["instruction"])
                    # The navigation routine is finished before evaluation metadata is consulted.
                    ref=references[ident]["locations"]
                    row["map_reference_coverage"]=bound_coverage(ref,floors)
                    row["metrics"]=score_episode(sim,official[ident],ref,cfg["success_distance_m"],row,row)
                    row["information"]={k:sum(d["retrieval"][k] for d in row["decisions"]) for k in
                                        ("original_events","retained_events","protected_events","retained_protected_events")}
                    row["reference_diagnostics"]=rank_diagnostics(row["decisions"],ref)
                    write_json(target,row)
                rows.append(row)
                summarize(root,rows)
                write_jsonl(root/"student_trajectories.jsonl",rows)
                print(f"{ident} {row['terminal']} SR={row['metrics']['sr']} Qwen={row['llm']['calls']}",flush=True)
            teacher=[]
            for r in read_traces(cap/"teacher_trajectories.jsonl"):
                ident=r["episode_id"]
                run={"steps":r["steps"][:r.get("task_end_step",len(r["steps"])-1)+1],"stopped":r["terminal"]=="teacher_stop","decisions":[],
                     "terminal":r["terminal"],"replans_after_failure":0}
                metrics=score_episode(sim,official[ident],references[ident]["locations"],cfg["success_distance_m"],run,r)
                teacher.append({"episode_id":ident,"terminal":r["terminal"],**metrics})
            write_json(root/"teacher_metrics.json",teacher)


if __name__=="__main__":
    main()
