"""Derive auditable single-setting figures from the frozen-map V2 experiment."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from cognitive_vln.io import read_json, write_json
from cognitive_vln.v2.build import read_traces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    root=parser.parse_args().run
    map_=read_json(root/"map/map.json")
    construction=read_json(root/"map/construction.json")
    traces=read_traces(root/"capture/teacher_trajectories.jsonl")
    rows=read_traces(root/"evaluation/student_trajectories.jsonl")
    if len(rows)!=len(read_json(root/"capture/split.json")["evaluation"]):
        raise ValueError("analysis requires the complete held-out run")
    teacher_positions=np.array([s["position"] for trace in traces for s in trace["steps"]])
    nodes=list(map_["geometry"]["nodes"].values())
    nearest=cKDTree(teacher_positions).query([row["position"] for row in nodes])[0]
    construction["node_distance_to_teaching_trace_m"]={
        "over_0_50_m":int((nearest>.50).sum()),"over_1_m":int((nearest>1).sum()),
        "median":float(np.median(nearest)),"max":float(np.max(nearest))}
    info=[decision["scoring"]["input_tokens"] for r in rows for decision in r["decisions"]
          if decision["scoring"]["mode"]=="qwen_logits"]
    diagnostics={
        "geometry":construction,"terminal_counts":dict(Counter(row["terminal"] for row in rows)),
        "failure_counts":dict(Counter(row["metrics"]["failure"] for row in rows if row["metrics"]["failure"])),
        "tokens_per_forward":{"median":float(np.median(info)),"p95":float(np.quantile(info,.95))},
        "movement_routes_above_4m":sum(c["distance_m"]>4 for r in rows for d in r["decisions"] for c in d["candidates"]),
        "selected_routes_above_4m":sum(c["distance_m"]>4 for r in rows for d in r["decisions"] for c in d["candidates"]
                                       if c["id"]==d["selected_id"]),
        "full_rendered_views":map_["source"]["views"],
        "reference_geometry_coverage":read_json(root/"figures/reference_coverage.json"),
        "metrics":read_json(root/"evaluation/summary.json"),
        "teacher_metrics":read_json(root/"evaluation/teacher_metrics.json"),
    }
    write_json(root/"evaluation/diagnostics.json",diagnostics)
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    for success,label,color,marker in [(0,"Did not meet benchmark", "#a76640","x"),(1,"Successful","#156087","o")]:
        subset=[r for r in rows if r["metrics"]["sr"]==success and r["metrics"]["ne_m"] is not None]
        axes[0].scatter([r["llm"]["input_tokens"] for r in subset],
                        [r["metrics"]["ne_m"] for r in subset],label=label,color=color,marker=marker)
    axes[0].axhline(3,color="#4b5962",ls="--",alpha=.55)
    axes[0].set(xlabel="Total input tokens / episode",ylabel="Final geodesic error (m)",
                title="Frozen V2 map • one evaluated setting")
    axes[0].legend(frameon=False)
    axes[1].hist(info,bins=14,color="#268198",edgecolor="white")
    axes[1].set(xlabel="Actual input tokens / Qwen forward",ylabel="Decisions",title="Decision input cost")
    fig.savefig(root/"figures/decision-cost.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
