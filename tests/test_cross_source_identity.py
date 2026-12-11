import numpy as np
from cognitive_vln.pipeline.surface_voxels import encode_surface, GRAPH_FIELD, GRAPH_VOXEL_M
from cognitive_vln.v3.cross_source_identity import propose_pairs,apply_verdicts

def row(x,original):
    pts=np.array([[x+i*.025,0.,j*.025] for i in range(12) for j in range(12)])
    return {"position":[x+.15,0.,.15],"attributes":[{"frame":"f001:"+("original_a" if original else "front"),
        "values":{GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M)}}]}

def verdicts():
    return {k:{"status":"confirmed","category":"chair","issues":[],"suspect_refs":[]} for k in ("a","b")}

def test_displaced_cross_source_only_explicit_same_identity_suppressed():
    rows={"a":row(0,False),"b":row(.05,True)}
    result=verdicts();pairs=propose_pairs(rows,result)
    assert len(pairs)==1
    pid=next(iter(pairs))
    same={"relation":"same_object","target_category":"chair","reference_category":"chair",
          "target_category_correct":True,"reference_category_correct":True}
    assert not apply_verdicts(result,pairs,{pid:same},{pid:False})
    assert not apply_verdicts(result,pairs,{pid:{**same,"relation":"distinct"}},{pid:True})
    merges=apply_verdicts(result,pairs,{pid:same},{pid:True})
    assert len(merges)==1 and next(iter(merges.values()))["preserve_reference"]
    assert sum(v["status"]=="confirmed" for v in result.values())==1

def test_same_source_and_distinct_veto_and_distant_never_proposed():
    assert not propose_pairs({"a":row(0,False),"b":row(.05,False)},verdicts())
    assert not propose_pairs({"a":row(0,False),"b":row(2,True)},verdicts())
    assert not propose_pairs({"a":row(0,False),"b":row(.05,True)},verdicts(),{frozenset(("a","b"))})


def test_render_primary_allows_many_native_witnesses_and_same_source_pairs():
    rows={"a":row(0,False),"b":row(.025,True),"c":row(.05,True)}
    result={k:dict(verdicts()["a"]) for k in rows}
    pairs=propose_pairs(rows,result,render_primary=True)
    assert len(pairs)==3
    assert all(p["reference"]=="a" for p in pairs.values() if p["cross_source"])
    same={"relation":"same_object","target_category":"chair","reference_category":"chair",
          "target_category_correct":True,"reference_category_correct":True}
    cross={pid:p for pid,p in pairs.items() if p["cross_source"]}
    merges=apply_verdicts(result,cross,{pid:same for pid in cross},
                          {pid:True for pid in cross},render_primary=True)
    assert set(merges)=={"b","c"}
    assert all(m["reference"]=="a" and m["preserve_reference"] for m in merges.values())
    assert result["a"]["status"]=="confirmed"


def test_render_primary_respects_distinct_donors():
    rows={"a":row(0,False),"b":row(.025,True),"c":row(.05,True)}
    result={k:dict(verdicts()["a"]) for k in rows}
    pairs=propose_pairs(rows,result,render_primary=True)
    same={"relation":"same_object","target_category":"chair","reference_category":"chair",
          "target_category_correct":True,"reference_category_correct":True}
    verdict={pid:same if p["cross_source"] else {**same,"relation":"distinct"} for pid,p in pairs.items()}
    merges=apply_verdicts(result,pairs,verdict,{pid:True for pid in pairs},render_primary=True)
    assert len(merges)==1
    assert result["a"]["status"]=="confirmed"
