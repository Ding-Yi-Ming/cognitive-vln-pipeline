#!/usr/bin/env python3
"""Run controlled frozen-map Qwen-9B ablations on the two archived splits.

A dry run validates the map and writes the archived configs without starting
Habitat or loading Qwen. A full run verifies task and weight identities before
reporting each variant's paired non-regression result.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cognitive_vln.io import file_digest
from cognitive_vln.v3.candidate_supplement import SUPPLEMENT_MODELS, RERANKER_SUPPLEMENT
from check_candidate_regression import compare, read_run

VARIANTS={"E0":None,"E1":("full",.10),"E2":("clauses",0.),
          "E3":("clauses",.10),"E4":("clauses",.15),"E5":("clauses",.025)}


def task_identity(protocol):
    return {str(r["id"]):(r["trajectory_id"],r["start"],r["rotation"],r["instruction"])
            for r in protocol["split"]["evaluation"]}


def load_baseline(archive):
    """Accept the original eval directory on the server or its exported ZIP."""
    path=Path(archive)
    protocols={}
    def add(proto,read_model):
        if proto.get("navigation_policy")!="map_only":
            return
        split=proto["settings"]["dataset_split"]
        if split in protocols:
            raise ValueError(f"duplicate archived split {split}")
        protocols[split]=(proto,read_model())
    if path.is_dir():
        for p in sorted(path.rglob("protocol.json")):
            add(json.loads(p.read_text()),lambda:json.loads(p.with_name("model.json").read_text()))
    elif path.is_file():
        with ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith("/protocol.json"):
                    continue
                add(json.loads(z.read(n)),lambda:json.loads(z.read(n.rsplit("/",1)[0]+"/model.json")))
    else:
        raise FileNotFoundError(path)
    if set(protocols)!={"train","val_seen"}:
        raise ValueError("expected archived train + val_seen")
    return protocols



def goal_coverage_summary(rows):
    """Evaluation-only diagnostics; no official goal is passed into retrieval."""
    episodes=list(rows.values())
    if not episodes or not all("goal_candidate_coverage_3m" in e for e in episodes):
        return None
    failed=[e for e in episodes if not e["threshold_metrics"]["3"]["sr"]]
    offered=lambda e: e["goal_candidate_coverage_3m"]["goal_endpoint_offered"]>0
    selected=lambda e: e["goal_candidate_coverage_3m"]["goal_endpoint_selected"]>0
    return {"episodes":len(episodes),"successes":len(episodes)-len(failed),
            "oracle_successes":sum(e["threshold_metrics"]["3"]["osr"] for e in episodes),
            "ever_goal_endpoint_offered":sum(offered(e) for e in episodes),
            "ever_goal_endpoint_selected":sum(selected(e) for e in episodes),
            "failures":len(failed),"failed_with_goal_endpoint_offered":sum(offered(e) for e in failed),
            "failed_with_goal_endpoint_selected":sum(selected(e) for e in failed)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,help="Original evaluation directory or archive ZIP")
    p.add_argument("--map",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--model",choices=SUPPLEMENT_MODELS,default="blink-8m-int8")
    p.add_argument("--model-dir",help="Override the local pinned model directory")
    p.add_argument("--weights",help="Qwen weight path, override only if file hashes match archive")
    p.add_argument("--python",default=sys.executable,help="Habitat-enabled Python")
    p.add_argument("--variants",choices=list(VARIANTS),nargs="+",default=["E4"],help="Default: one fixed Blink pilot, E4 (clauses, gap .15)")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    model_dir=a.model_dir or ("models/comparison/qwen3-reranker-4b" if a.model==RERANKER_SUPPLEMENT else
        "models/ettin-reranker-17m-v1" if a.model=="ettin-17m" else f"models/comparison/{a.model}")
    baseline,bhash=read_run(a.archive,"compact")
    digest=file_digest(a.map)
    if digest!=bhash:p.error("map is not identical to the archive")
    protocols=load_baseline(a.archive)
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    configs={}
    for split,(proto,model) in protocols.items():
        if proto["map_sha256"]!=digest:raise ValueError("map mismatch between splits")
        cfg=proto["settings"]
        configs[split]=root/f"{split}.json"
        text=json.dumps(cfg,indent=2,ensure_ascii=False)
        if configs[split].exists() and json.loads(configs[split].read_text())!=cfg:
            raise ValueError(f"conflicting config {configs[split]}")
        configs[split].write_text(text)
    results={}
    for variant in a.variants:
        for split in ("train","val_seen"):
            proto,model=protocols[split]
            out=root/variant/split
            cmd=[a.python,"-u","-m","cognitive_vln.cli","evaluate","--config",str(configs[split]),
                 "--map",a.map,"--output",str(out),"--weights",a.weights or proto["settings"]["student"]["weights"],
                 "--navigation-policy","map_only","--modes","compact","--all-scene-tasks"]
            if VARIANTS[variant]:
                strategy,gap=VARIANTS[variant]
                cmd+=["--candidate-supplement",model_dir,"--candidate-supplement-model",a.model,"--candidate-supplement-strategy",strategy,
                      "--candidate-supplement-gap",str(gap)]
            print(shlex.join(cmd),flush=True)
            if a.dry_run:continue
            subprocess.run(cmd,check=True)
            actual=json.loads((out/"protocol.json").read_text())
            actual_model=json.loads((out/"model.json").read_text())
            if actual["map_sha256"]!=digest or task_identity(actual)!=task_identity(proto):
                raise ValueError(f"task or map identity changed in {variant}/{split}")
            identity_key="weight_files" if "weight_files" in model else "file_hashes"
            if identity_key not in actual_model or actual_model[identity_key]!=model[identity_key]:
                raise ValueError(f"Qwen weights changed in {variant}/{split}")
        if not a.dry_run:
            rows,newhash=read_run(root/variant,"compact")
            if newhash!=bhash:raise ValueError("map identity changed")
            result=compare(baseline,rows)
            if a.model==RERANKER_SUPPLEMENT:
                result["goal_coverage_3m"]={"baseline":goal_coverage_summary(baseline),
                                           "experiment":goal_coverage_summary(rows)}
            result["metrics"]={r:{k:sum(e["threshold_metrics"][r][k] for e in rows.values())/len(rows)
                                  for k in ("sr","spl","ne_m","ndtw","osr","path_m")} for r in ("3","0.75")}
            result["wrong_stop_count"]={r:sum(e["threshold_metrics"][r]["wrong_stop"] for e in rows.values()) for r in ("3","0.75")}
            decisions=[d for e in rows.values() for d in e["decisions"]]
            result["decisions"]=len(decisions)
            result["mean_move_candidates"]=sum(sum(o["kind"] in {"known","local"} for o in d["candidates"]) for d in decisions)/max(1,len(decisions))
            result["mean_qwen_input_tokens"]=sum(d["scoring"].get("input_tokens",0) for d in decisions)/max(1,len(decisions))
            result["mean_episode_seconds"]=sum(r["seconds"] for r in rows.values())/len(rows)
            logs=[d.get("candidate_ranking") for d in decisions if d.get("candidate_ranking") is not None]
            if VARIANTS[variant]:
                result["supplement_calls"]=len(logs)
                result["supplement_added_total"]=sum(len(log.get("supplement_goals",[])) for log in logs)
                result["supplement_selected_count"]=sum(
                    any(o.get("id")==d.get("selected_id") and o.get("goal") in
                        (d.get("candidate_ranking") or {}).get("supplement_goals",[])
                        for o in d["candidates"]) for d in decisions)
                result["supplement_errors"]=sum("error" in log for log in logs)
                result["supplement_missing"]=len(decisions)-len(logs)
                result["supplement_seconds_mean"]=sum(log["seconds"] for log in logs)/max(1,len(logs))
                result["score_seconds_mean"]=sum(log.get("score_seconds",0.) for log in logs)/max(1,len(logs))
                if a.model==RERANKER_SUPPLEMENT:
                    rlogs=[log["reranker_candidate_scoring"] for log in logs if "reranker_candidate_scoring" in log]
                    result["candidate_reranker_input_tokens"]=sum(log["input_tokens"] for log in rlogs)
                    result["candidate_reranker_calls"]=sum(log["calls"] for log in rlogs)
                    result["candidate_reranker_model_seconds"]=sum(log["model_seconds"] for log in rlogs)
                if not result["supplement_calls"] or result["supplement_errors"] or result["supplement_missing"]:
                    result["pass"]=False
            results[variant]=result
            (root/"comparison.json").write_text(json.dumps(results,indent=2))
            print(variant,json.dumps(result),flush=True)
    return 0 if all(r["pass"] for r in results.values()) else 1


if __name__=="__main__":raise SystemExit(main())

