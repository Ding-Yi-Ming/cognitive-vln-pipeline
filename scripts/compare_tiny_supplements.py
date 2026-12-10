#!/usr/bin/env python3
"""Compare tiny models with the exact same archived route pool and additive policy."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cognitive_vln.reasoning.candidate_supplement import load_supplement, SUPPLEMENT_MODELS, rank_clauses,supplement_ids


def run(tasks,model,strategy,gap):
    groups=defaultdict(list)
    for t in tasks:groups[t["trajectory_id"]].append(t)
    failed=[t for t in tasks if not t["historical_success_3m"] and any(s["historical_success_3m"] for s in groups[t["trajectory_id"]])]
    rows={}
    for t in tasks:
        base=t["historical_candidate_ids"];pool=t["pool"];started=perf_counter()
        clauses=rank_clauses(model,t["instruction"],t["query"],[p["goal"] for p in pool],
                             [p["description"] for p in pool],strategy=strategy,gap=gap)
        extra=supplement_ids(clauses,base,14-len(base))
        rows[t["episode"]]={"goals":base+extra,"extra":extra,"score_seconds":perf_counter()-started}
    def sel(t):return set(rows[t["episode"]]["goals"])
    good=[t for t in tasks if t["historical_success_3m"]]
    metrics={"tasks":len(tasks),"mean_moves":mean(len(r["goals"]) for r in rows.values()),
             "successful_first_retained":sum(t["historical_first"] in sel(t) for t in good),
             "success_count":len(good),"failed_with_successful_sibling":len(failed),
             "failed_sibling_exact":sum(any(s["historical_success_3m"] and s["historical_first"] in sel(t) for s in groups[t["trajectory_id"]]) for t in failed),
             "failed_sibling_near":sum(any(s["historical_success_3m"] and bool(sel(t)&set(s["within_1m_historical_endpoint"])) for s in groups[t["trajectory_id"]]) for t in failed),
             "sink_in_candidates":sum("g00130" in rows[t]["goals"] for t in ("10154","10155","10156") if t in rows),
             "mean_score_ms":1000*mean(r["score_seconds"] for r in rows.values())}
    return {"model":model.meta,"strategy":strategy,"gap":gap,"metrics":metrics,"episodes":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--pool",required=True)
    p.add_argument("--output",required=True);p.add_argument("--models",nargs="+",choices=SUPPLEMENT_MODELS,default=list(SUPPLEMENT_MODELS[:3]))
    p.add_argument("--gaps",type=float,nargs="+",default=[0,.025,.1,.15])
    p.add_argument("--model-root",default="models/comparison");p.add_argument("--ettin-dir",default="models/ettin-reranker-17m-v1")
    a=p.parse_args();tasks=json.loads(Path(a.pool).read_text())["tasks"]
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    result={}
    for name in a.models:
        model=load_supplement(name,a.ettin_dir if name=="ettin-17m" else Path(a.model_root)/name)
        for gap in a.gaps:
            key=f"{name}:{gap}";result[key]=run(tasks,model,"clauses",gap)
            print(key,json.dumps(result[key]["metrics"]),flush=True)
            output.write_text(json.dumps(result,indent=2))


if __name__=="__main__":main()
