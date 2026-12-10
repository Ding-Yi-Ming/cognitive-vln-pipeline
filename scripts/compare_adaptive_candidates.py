#!/usr/bin/env python3
"""Variable-length Blink supplementation on an archived initial-pose route pool."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cognitive_vln.reasoning.candidate_supplement import BlinkSupplement, rank_clauses, supplement_ids, ACTION_LABELS


def evaluate(tasks, model, gap):
    groups=defaultdict(list)
    for t in tasks: groups[t["trajectory_id"]].append(t)
    successes=[t for t in tasks if t["historical_success_3m"] and t["historical_first"] is not None]
    failures=[t for t in tasks if not t["historical_success_3m"] and any(x["historical_success_3m"] for x in groups[t["trajectory_id"]])]
    rows={}
    for t in tasks:
        base=t["historical_candidate_ids"]
        clauses=rank_clauses(model,t["instruction"],t["query"],[p["goal"] for p in t["pool"]],
                             [p["description"] for p in t["pool"]],gap=gap)
        extra=supplement_ids(clauses,base,len(ACTION_LABELS)-2-len(base))
        rows[t["episode"]]={"base":base,"extra":extra,"combined":base+extra,"clauses":clauses}
    def selected(t): return set(rows[t["episode"]]["combined"])
    stats={"tasks":len(tasks),"gap":gap,"historical_success_count":len(successes),
           "historical_first_retained":sum(t["historical_first"] in selected(t) for t in successes),
           "all_original_candidates_retained":sum(r["combined"][:len(r["base"])]==r["base"] for r in rows.values()),
           "mean_base":mean(len(r["base"]) for r in rows.values()),
           "mean_combined":mean(len(r["combined"]) for r in rows.values()),
           "combined_range":[min(len(r["combined"]) for r in rows.values()),max(len(r["combined"]) for r in rows.values())],
           "supplement_count_distribution":dict(sorted(Counter(len(r["extra"]) for r in rows.values()).items())),
           "clause_count_distribution":dict(sorted(Counter(len(c["eligible"]) for r in rows.values() for c in r["clauses"]).items())),
           "failed_sibling_count":len(failures),
           "failed_sibling_exact":sum(any(x["historical_success_3m"] and x["historical_first"] in selected(t) for x in groups[t["trajectory_id"]]) for t in failures),
           "failed_sibling_near":sum(any(x["historical_success_3m"] and bool(set(x["within_1m_historical_endpoint"])&selected(t)) for x in groups[t["trajectory_id"]]) for t in failures),
           "sink_cases":{t["episode"]:"g00130" in selected(t) for t in tasks if t["episode"] in {"10154","10155","10156"}}}
    return {"metrics":stats,"episodes":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",required=True)
    p.add_argument("--model-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--gaps",nargs="+",type=float,default=[0,.025,.05,.075,.1,.15,.2])
    a=p.parse_args()
    model=BlinkSupplement(a.model_dir)
    tasks=json.loads(Path(a.pool).read_text())["tasks"]
    results={str(g):evaluate(tasks,model,g) for g in a.gaps}
    for r in results.values(): print(json.dumps(r["metrics"],ensure_ascii=False))
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({"scope":"initial-pose candidate coverage only; no closed-loop navigation",
                               "model":model.meta,"variants":results},indent=2))


if __name__=="__main__": main()
