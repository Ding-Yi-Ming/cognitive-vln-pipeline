"""Learned candidate proposal regression tests (no model download required)."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from cognitive_vln.reasoning.candidate_ranker import select_candidates, passage_text
from cognitive_vln.reasoning.navigation import Planner
from cognitive_vln.mapping.geometry import graph_distances


def option(node, label="sink", confidence="verified"):
    return {"goal": node, "direction": "left", "distance_m": 2., "regions": ["r"],
            "destination": {"targets": [{"name": label, "semantic_confidence": confidence}]}, "evidence": []}


def test_learned_ranker_sees_all_and_not_limited_by_heading():
    planner=SimpleNamespace(nodes={"x":{"regions":["r"]}}, regions={"r":{"label":"bathroom"}}, entities={})
    seen=[]
    def score(query, docs):
        seen.extend(docs)
        assert "walk to the basin" in query
        assert "bathroom" in query
        return list(range(len(docs)))
    pool=[option(f"n{i}") for i in range(12)]
    selected,log=select_candidates(SimpleNamespace(score=score),planner,"x","walk to the basin",{},pool,set(),8)
    assert len(seen)==12 and log["pool_size"]==12
    assert [x["goal"] for x in selected]==[f"n{i}" for i in range(11,3,-1)]
    assert sum(r["selected"] for r in log["ranking"])==8
    assert all("n11" not in text for text in seen)


def test_replan_no_duplicate_or_unverified_semantics():
    planner=SimpleNamespace(nodes={},regions={"r":{"label":"bathroom"}},entities={})
    ranker=SimpleNamespace(score=lambda q,d:[10.,1.])
    selected,_=select_candidates(ranker,planner,None,"walk",{},[option("a"),option("b")],{"a"},1)
    assert [s["goal"] for s in selected]==["b"]
    assert "mystery" not in passage_text(planner,option("a","mystery","possible"))
    with pytest.raises(ValueError):
        select_candidates(SimpleNamespace(score=lambda q,d:[float("nan")]),planner,None,"walk",{},[option("a")],set(),1)


def test_learned_pool_includes_low_node_even_when_not_lexical_target():
    nodes={name:{"position":[float(i),0.,0.],"regions":[],"floor":0,"roles":[],"entities":[],"adjacent":[]}
           for i,name in enumerate(("a","intermediate","remote"))}
    edges={}
    for a,b in (("a","intermediate"),("intermediate","remote")):
        for start,end in ((a,b),(b,a)):
            eid=start+">"+end
            edges[eid]={"from":start,"to":end,"path":[nodes[start]["position"],nodes[end]["position"]],"length_m":1.}
            nodes[start]["adjacent"].append(eid)
    data={"geometry":{"nodes":nodes,"edges":edges},"semantic":{"entities":{},"regions":{},"relations":{}},
          "decision_graph":{"nodes":["a","intermediate"],"edges":{}},"settings":{"robot_clearance_m":.1}}
    cfg={"evidence":{"allow_local_candidates":False}}
    p=Planner(data,[],cfg,policy="map_only",candidate_ranker=object())
    costs,parents=graph_distances(nodes,edges,"a")
    goals={n:(d,"a",parents) for n,d in costs.items() if d>=.6}
    with patch.object(p,"steerable",return_value=True):
        pool,_=p.mapped_routes(nodes["a"]["position"],np.array([1.,0.,0.]),None,"a",goals,set(),"topology")
    assert "remote" in pool
    with patch.object(p,"steerable",return_value=False):
        pool,_=p.mapped_routes(nodes["a"]["position"],np.array([1.,0.,0.]),None,"a",goals,set(),"topology")
    assert not pool
    with pytest.raises(ValueError):
        Planner(data,[],cfg,policy="extended",candidate_ranker=object())
