from types import SimpleNamespace
import numpy as np
import pytest

from cognitive_vln.reasoning.candidate_supplement import rank_clauses, supplement_ids, split_instruction


def rank(scores, instruction="walk to the sofa"):
    return rank_clauses(SimpleNamespace(score=lambda q,p: scores), instruction,
        "Navigation instruction: "+instruction+" Current region: living room. Already travelled: start of instruction.",
        [str(i) for i in range(len(scores))],["route"]*len(scores))


def ids(rows):
    return [[r["goal"] for r in c["eligible"]] for c in rows]


def test_variable_counts_and_no_padding():
    assert ids(rank([.8,.1,.1,.1]))==[["0"]]
    assert ids(rank([.8,.79,.78,.1,.1,.1,.1]))==[["0","1","2"]]
    assert ids(rank([.5,.5,.5]))==[[]]
    assert ids(rank([.8,.1,.1,.1],"stop here"))==[]
    assert supplement_ids(rank([.8,.1,.1,.1]),["0"],14)==[]
    assert supplement_ids(rank([.8,.79,.78,.1,.1,.1,.1]),["0"],14,["1"])==["2"]


def test_clause_order_and_actual_capacity():
    assert split_instruction("Go to the kitchen and then turn left. Stop here.")==["Go to the kitchen","turn left"]
    r=rank([.8,.79,.78,.1,.1,.1,.1],"walk to the sofa and then turn right")
    assert len(r)==2 and "Previous instruction step: walk to the sofa" in r[1]["query"]
    assert supplement_ids(r,["0"],1)==["1"]
    assert supplement_ids(r,["0"],0)==[]
    with pytest.raises(ValueError):
        rank([.5,float("nan")])


def test_planner_adds_after_all_base_actions():
    from cognitive_vln.reasoning.navigation import Planner
    from unittest.mock import patch
    # A real Planner.options call using a minimal checked graph and route
    # materializer. The original route selection must never see learned rows.
    nodes={f"n{i}":{"position":[float(i),0.,0.],"regions":[],"floor":0,"roles":[],"entities":[],"adjacent":[]} for i in range(7)}
    edges={}
    for i in range(6):
        for a,b in [(i,i+1),(i+1,i)]:
            x,y=f"n{a}",f"n{b}"
            eid=x+">"+y
            edges[eid]={"from":x,"to":y,"path":[nodes[x]["position"],nodes[y]["position"]],"length_m":1.}
            nodes[x]["adjacent"].append(eid)
    data={"geometry":{"nodes":nodes,"edges":edges},"semantic":{"entities":{},"regions":{},"relations":{}},
          "decision_graph":{"nodes":["n0","n1"],"edges":{}},"settings":{"robot_clearance_m":.1}}
    cfg={"evidence":{"allow_local_candidates":False,"max_moves":1,"max_route_m":10}}
    def run(model=None):
        p=Planner(data,[],cfg,policy="map_only",candidate_supplement=model)
        def materialize(start,forward,node,path,route,via,kind,**kwargs):
            return {"goal":node,"kind":kind,"path":path,"edges":route,"direction":"straight","distance_m":float(path[-1][0]),"regions":[],"destination":{"targets":[]},"evidence":[]}
        with patch.object(p,"anchor_list",return_value=[(0.,"n0")]),patch.object(p,"steerable",return_value=True),patch.object(p,"candidate",side_effect=materialize),patch.object(p,"nearby_approaches",return_value=[]),patch.object(p,"floor",return_value=None),patch("cognitive_vln.reasoning.navigation.smooth_path",side_effect=lambda f,path:path),patch.object(p,"update_target_scope"),patch("cognitive_vln.reasoning.navigation.map_only_policy.cached_mentions",return_value=[]),patch("cognitive_vln.reasoning.navigation.map_only_policy.query_anchors",side_effect=lambda p,*a,**kw:(setattr(p,"pending_objective_nodes",set()) or (set(),set()))):
            _,out,_=p.options([0.,0.,0.],np.array([1.,0.,0.]),None,"walk to sofa",{"movements":[]},set())
        return out,p.candidate_ranking
    base,_=run()
    def score(q,d):
        return [.1,.1,.79,.8,.1,.1]
    augmented,log=run(SimpleNamespace(score=score))
    assert "error" not in log,log
    assert augmented[:len(base)]==base
    assert [x["goal"] for x in augmented[len(base):]]==["n4","n3"]
    assert [x["id"] for x in augmented]==list("ABCDE")
    def failed(q,d):
        raise RuntimeError("inference failed")
    same,log=run(SimpleNamespace(score=failed))
    assert same==base and "error" in log


def test_paired_regression_gate():
    from scripts.check_candidate_regression import compare
    def row(a,b):
        return {"threshold_metrics":{"3":{"sr":a},"0.75":{"sr":b}}}
    old={"x":row(1,1),"y":row(0,0)}
    assert compare(old,{"x":row(1,1),"y":row(1,1)})["pass"]
    assert not compare(old,{"x":row(1,0),"y":row(1,1)})["pass"]
    assert not compare(old,{"x":row(1,1)})["pass"]


def test_full_and_top_one_ablation():
    instruction="walk to the sofa and then turn right"
    q="Navigation instruction: "+instruction+" Current region: living room. Already travelled: start of instruction."
    model=SimpleNamespace(score=lambda q,d:[.8,.8,.1,.1,.1,.1])
    args=(model,instruction,q,["a","b","c","d","e","f"],["route"]*6)
    assert ids(rank_clauses(*args,gap=0))==[["a"],["a"]]
    r=rank_clauses(*args,strategy="full",gap=.1)
    assert len(r)==1 and r[0]["query"]==q and ids(r)==[["a","b"]]
    with pytest.raises(ValueError):
        rank_clauses(*args,strategy="invalid")
