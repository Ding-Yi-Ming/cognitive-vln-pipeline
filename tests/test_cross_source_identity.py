import numpy as np
from cognitive_vln.pipeline.surface_voxels import encode_surface, GRAPH_FIELD, GRAPH_VOXEL_M
from cognitive_vln.semantic.cross_source_identity import propose_pairs,apply_verdicts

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


def test_group_partition_covers_edges_and_vetoes_distinct_members():
    from cognitive_vln.semantic.group_identity_review import plan_groups,partition_verdicts
    pairs={"p1":{"target":"b","reference":"a","cross_source":True},
           "p2":{"target":"c","reference":"a","cross_source":True},
           "p3":{"target":"d","reference":"c"}}
    groups=plan_groups(pairs,max_members=3)
    assert all(len(g["members"])<=3 for g in groups)
    assert sorted(pid for g in groups for pid in g["pairs"])==sorted(pairs)
    raw,distinct=partition_verdicts({"objects":[{"members":["a","b"],"evidence":"same backrest"},
        {"members":["c"],"evidence":"separate chair"}],
        "categories":{"a":"chair","b":"chair","c":"chair"},"uncertain":[]},
        ["a","b","c"],{k:pairs[k] for k in ("p1","p2")})
    assert raw["p1"]["relation"]=="same_object"
    assert raw["p2"]["relation"]=="distinct"
    assert frozenset(("b","c")) in distinct

def test_bad_group_partition_cannot_merge():
    import pytest
    from cognitive_vln.semantic.group_identity_review import partition_verdicts
    with pytest.raises(ValueError):
        partition_verdicts({"objects":[{"members":["a","a"],"evidence":"same"}],
            "categories":{"a":"chair"},"uncertain":["b"]},["a","b"],{})

def test_group_batching_and_image_indices():
    from cognitive_vln.semantic.group_identity_review import spatial_batches,deduplicate_images
    assert spatial_batches(["a","b","c","d"],{"p":{"target":"a","reference":"d"}},2)==[["a","d"],["b","c"]]
    ctx={"a":{"image_layout":[{"image":1},{"image":3}],
              "identity_conflicts":[{"reference_image_layout":[{"image":4}]}]}}
    assert deduplicate_images(["outline-a","outline-b","outline-a","outline-b"],ctx)==["outline-a","outline-b"]
    assert [x["image"] for x in ctx["a"]["image_layout"]]==[1,1]
    assert ctx["a"]["identity_conflicts"][0]["reference_image_layout"][0]["image"]==2

def test_cross_source_large_carrier_fragment_not_center_gated():
    # A native fragment lies on one end of a long rendered sofa.
    pts=np.array([[i*.025,0.,j*.025] for i in range(200) for j in range(12)])
    full={"position":[2.5,0.,.15],"attributes":[{"frame":"f001:front",
          "values":{GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M)}}]}
    rows={"a":full,"b":row(0,True)}
    result={k:{**v,"category":"sofa"} for k,v in verdicts().items()}
    pairs=propose_pairs(rows,result,render_primary=True)
    assert len(pairs)==1 and next(iter(pairs.values()))["reference"]=="a"


def test_disjoint_identity_groups_share_request_without_exceeding_budget():
    from cognitive_vln.semantic.group_identity_review import plan_groups,pack_groups
    pairs={f"p{i}":{"target":f"t{i}","reference":f"r{i}"} for i in range(12)}
    groups=plan_groups(pairs)
    packs=pack_groups(groups)
    assert len(packs)==3
    for pack in packs:
        ids=[eid for _,g in pack for eid in g["members"]]
        assert len(ids)==len(set(ids))<=8
    assert sorted(pid for pack in packs for _,g in pack for pid in g["pairs"])==sorted(pairs)


def test_gpt_same_object_overrules_prior_labels_and_open_name():
    from cognitive_vln.semantic.cross_source_identity import apply_verdicts
    from cognitive_vln.semantic.local_category_agreement import gpt_category
    result={k:{"status":"confirmed","category":"refrigerator"} for k in ("a","b")}
    pairs={"x":{"target":"b","reference":"a","point_candidate":False,"distance_m":.4}}
    v={"relation":"same_object","target_category":"dishwasher","reference_category":"dishwasher",
       "target_category_correct":False,"reference_category_correct":False}
    assert set(apply_verdicts(result,pairs,{"x":v},{"x":True},render_primary=True))=={"b"}
    assert result["a"]["category"]=="dishwasher"
    assert result["b"]["status"]=="rejected"
    assert gpt_category("wall mounted soap holder")=="wall mounted soap holder"
    result={k:{"status":"confirmed","category":"table"} for k in ("a","b")}
    v.update(relation="distinct",target_category="soap holder",reference_category="dishwasher")
    assert not apply_verdicts(result,pairs,{"x":v},{"x":True},render_primary=True)
    assert result["a"]["category"]=="dishwasher"
    assert result["b"]["category"]=="soap holder"


def test_cached_identity_replay_uses_old_wrong_label_verdict():
    from cognitive_vln.semantic.cross_source_identity import replay_identity_reviews
    rows={k:{"category":"refrigerator","attributes":[]} for k in ("a","b")}
    review={"pairs":{"x":{"target":"b","reference":"a","point_candidate":False,"distance_m":.4}},
            "verdicts":{"x":{"relation":"same_object","target_category":"dishwasher","reference_category":"dishwasher",
                             "target_category_correct":False,"reference_category_correct":False}},
            "coverage":{"x":True}}
    final,report=replay_identity_reviews(rows,{"cross_source_identity_review":review})
    assert set(final)=={"a"} and final["a"]["category"]=="dishwasher"
    assert rows["a"]["category"]=="refrigerator" and report["gpt_calls"]==0


def test_identity_replay_cannot_reuse_aquarium_point_for_painting():
    from cognitive_vln.pipeline.point_landmarks import POINT_MODE
    from cognitive_vln.semantic.cross_source_identity import replay_identity_reviews

    rows = {"a": {"category": "aquarium", "localization_mode": POINT_MODE,
                  "attributes": [{"values": {"material_hint": "glass", "proposal_hint": "aquarium"}}]},
            "b": {"category": "chair", "attributes": []}}
    review = {"pairs": {"x": {"reference": "a", "target": "b", "point_candidate": True, "distance_m": .4}},
              "verdicts": {"x": {"relation": "distinct", "reference_category": "painting",
                                 "target_category": "chair", "reference_category_correct": False,
                                 "target_category_correct": True}}, "coverage": {"x": True}}
    active, report = replay_identity_reviews(rows, {"cross_source_identity_review": review})
    assert set(active) == {"b"}
    assert report["category_corrections"]["a"]["excluded"] == "reviewed_category_requires_surface"
    assert rows["a"]["category"] == "aquarium"
