"""GPT-first region hierarchy: offline tests with observed topology fixtures."""
from copy import deepcopy
from math import dist
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from PIL import Image

import numpy as np
import pytest

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.semantic import LANDMARK_HIERARCHY_PROTOCOL
from cognitive_vln.semantic.annotation import geometry_review_scopes, audit_region_connectivity
from cognitive_vln.semantic import global_regions as gr
from cognitive_vln.semantic.navigation import Planner
from cognitive_vln.semantic.map_only_policy import query_anchors
from cognitive_vln.semantic.map_only_retrieval import decision_input


def fixture():
    # Four real navigable spaces, each with four geometry nodes. They share one
    # physical component; old arbitrary semantic borders are not constraints.
    nav=np.ones((16,4),dtype=bool)
    f=Floor(0,0.,.5,(0,0),nav,~nav,np.full(nav.shape,.5),nav)
    nodes={}; index={}; edges={}
    for x in (1,2,5,6,9,10,13,14):
        for z in (1,2):
            n=f"n{x:02}_{z}"
            nodes[n]=dict(cell=[x,z],position=f.xyz((x,z)),floor=0,clearance_m=.5,
                          adjacent=[],roles=["transit"],entities=[],evidence_refs=[])
            index[f"{n}:front"]=n
    for a,u in nodes.items():
        for b,v in nodes.items():
            x,z=u["cell"]; xx,zz=v["cell"]
            if a==b or not ((x==xx and abs(z-zz)==1) or (z==zz and abs(x-xx) in (1,3))):continue
            points=[u["position"],v["position"]]
            eid=f"{a}>{b}";u["adjacent"].append(eid)
            edges[eid]={"from":a,"to":b,"path":points,"length_m":dist(*points),"clearance_m":.5}
    scopes=geometry_review_scopes([f],nodes);sid=next(iter(scopes))
    scopes[sid]["evidence_refs"]=list(index)
    scoped={"source":{"scene":"fixture","landmark_hierarchy_protocol":LANDMARK_HIERARCHY_PROTOCOL},
            "geometry":{"nodes":nodes,"edges":edges},"floor_maps":[f.dictionary()],
            "settings":{"robot_clearance_m":.1},
            "semantic":{"regions":scopes,"entities":{},"relations":{}}}
    original=deepcopy(scoped)
    original["semantic"]["regions"]={"old_watershed_1":{},"old_watershed_2":{}}
    def leaf(name,smaller_x):
        return {"category":name,"features":[],"status":"confirmed",
                "evidence_refs":[r for r,n in index.items() if smaller_x<=nodes[n]["cell"][0]<=smaller_x+1]}
    children=[leaf("bedroom",1),leaf("bathroom",5),leaf("balcony",9)]
    suite={"category":"bedroom suite","features":[],"status":"confirmed",
           "evidence_refs":children[0]["evidence_refs"],"children":children}
    review={"scene":"fixture","scopes":{sid:{"regions":[suite,leaf("living room",13)]}}}
    return original,scoped,index,review,sid


def test_suite_natural_hierarchy_and_navigation():
    old,scoped,index,review,sid=fixture()
    before=deepcopy(old)
    result=gr.apply_global_review(old,scoped,review,list(index),index)
    assert old==before
    leaves=result["semantic"]["regions"]; groups=result["semantic"]["region_groups"]
    assert len(leaves)==4 and len(groups)==1
    gid,suite=next(iter(groups.items()))
    assert suite["category"]=="bedroom suite"
    assert [leaves[c]["category"] for c in suite["children"]]==["bedroom","bathroom","balcony"]
    assert len(suite["nodes"])==12
    assert all(len(r["nodes"])==4 and r["area_m2"]>=1.5 for r in leaves.values())
    assert sum(len(r["nodes"]) for r in leaves.values())==len(old["geometry"]["nodes"])
    for n,node in result["geometry"]["nodes"].items():
        assert len(node["regions"])==1 and n in leaves[node["regions"][0]]["nodes"]
    assert result["geometry"]["edges"].keys()==old["geometry"]["edges"].keys()
    for eid,e in old["geometry"]["edges"].items():
        assert result["geometry"]["edges"][eid]["path"]==e["path"]
    audit=audit_region_connectivity(result)
    assert audit["connected"] and audit["connection_pairs"]==3
    assert audit["regions_with_high_level_anchor"]==4
    assert audit["hierarchy"]=={"leaf_regions":4,"parent_regions":1,"connected":True}
    assert set(suite["anchors"])<=set(result["decision_graph"]["nodes"])
    planner=Planner(result,[],{"evidence":{"history_full":12,"history_compact":4}},policy="map_only")
    regions,anchors=query_anchors(planner,"Go into the suite.")
    assert regions==set(suite["leaf_regions"]) and anchors==set(suite["anchors"])
    bedroom=suite["children"][0]
    assert query_anchors(planner,"Go to the bedroom.")==({bedroom},set(leaves[bedroom]["anchors"]))
    bath=suite["children"][1]
    assert query_anchors(planner,"Go to the bathroom.")==({bath},set(leaves[bath]["anchors"]))
    packet=decision_input(planner,None,[0,0,0],[0,0,1],[],
                          {"movements":[]},"Go to bathroom.","compact","region_topology")
    assert packet["environment"]["region_hierarchy"][gid]["name"]=="bedroom suite"
    assert set(packet["environment"]["region_hierarchy"][gid]["children"])==set(suite["children"])
    assert all(gid not in n["regions"] for n in result["geometry"]["nodes"].values())


def test_flat_room_is_valid_and_optional_tiny_child_rejected():
    old,scoped,index,review,sid=fixture()
    suite=review["scopes"][sid]["regions"][0]
    # Split one bedroom into a tiny bed-side region; there are only 2 station nodes.
    first=suite["children"][0]
    refs=first["evidence_refs"]
    first["evidence_refs"]=refs[:2]
    suite["children"].insert(1,dict(category="sleeping area",features=[],status="confirmed",evidence_refs=refs[2:]))
    with pytest.raises(ValueError,match="too fine|only .* geometry node"):
        gr.apply_global_review(old,scoped,review,list(index),index)
    # A plain room without hierarchy is always supported.
    review["scopes"][sid]["regions"]=[dict(category="bedroom",features=[],status="confirmed",evidence_refs=list(index))]
    result=gr.apply_global_review(old,scoped,review,list(index),index)
    assert len(result["semantic"]["regions"])==1
    assert not result["semantic"]["region_groups"]


def test_conflicting_evidence_and_disconnected_parent_rejected():
    old,scoped,index,review,sid=fixture()
    suite,living=review["scopes"][sid]["regions"]
    invalid=deepcopy(review)
    invalid["scopes"][sid]["regions"][0]["children"][1]["evidence_refs"].append(suite["evidence_refs"][0])
    with pytest.raises(ValueError,match="same observation station"):
        gr.apply_global_review(old,scoped,invalid,list(index),index)
    bath=suite["children"].pop(1)
    review["scopes"][sid]["regions"].append(bath)
    with pytest.raises(ValueError,match="connected union"):
        gr.apply_global_review(old,scoped,review,list(index),index)


def test_real_stage_retries_and_global_prompt(tmp_path):
    old,scoped,index,review,sid=fixture()
    invalid=deepcopy(review);invalid["scopes"][sid]["regions"][0]["children"]=review["scopes"][sid]["regions"][0]["children"][:1]
    teacher=MagicMock(cache_hits=0,calls=2)
    scoped["frames"]={}
    for ref in index:
        frame,view=ref.split(":"); path=tmp_path/f"{frame}.png"
        Image.new("RGB",(64,64)).save(path)
        scoped["frames"][frame]={"views":{view:{"rgb":path.name}}}
    with patch.object(gr,"scope_map",return_value=scoped), \
         patch.object(gr,"prepare",return_value=({"scene":"fixture","regions":{sid:{}}, "selected_view_refs":list(index)},[],index)), \
         patch.object(gr,"MappingTeacher",return_value=teacher), \
         patch.object(teacher,"json_request",side_effect=[invalid,review]) as request:
        out=gr.run_global_review(old,tmp_path,[],tmp_path,{"max_calls_total":2})
    assert request.call_count==2
    assert "bathroom and balcony" in request.call_args.args[0]
    assert "validation_error" in request.call_args.args[1]
    assert request.call_args.args[1]["previous_scope_tree"]==invalid["scopes"][sid]
    assert all("repair-" in p.name for p in request.call_args.args[2])
    assert out["source"]["region_partition_protocol"]==gr.GLOBAL_REGION_PROTOCOL
    assert (tmp_path/"region_connectivity_audit.json").exists()


def test_global_view_selection_covers_distinct_stations():
    _,scoped,index,_,_=fixture()
    index.update({r.replace(":front",":left"):n for r,n in list(index.items())})
    selected=gr.select_global_views(scoped,index,[],12)
    assert len(selected)==12
    assert len({index[r] for r in selected})>=8

def test_distinct_camera_cells_can_share_prepartition_sparse_anchor():
    from cognitive_vln.semantic.camera_region_binding import CameraViewIndex
    old,scoped,idx,review,sid=fixture()
    rows={}
    for ref,n in idx.items():
        node=scoped["geometry"]["nodes"][n]
        rows[ref]={"geometry_anchor_node":n,"binding_status":"bound",
                   "camera_grid_cell":node["cell"]}
    # Two cameras on opposite sides can initially bind to the same sparse node.
    rows["n05_1:front"]["geometry_anchor_node"]="n02_1"
    result=gr.apply_global_review(old,scoped,review,list(idx),CameraViewIndex(rows))
    assert result["geometry"]["nodes"]["n05_1"]["regions"]!=result["geometry"]["nodes"]["n02_1"]["regions"]
