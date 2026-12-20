"""Risk routing and measured-only geometry guards (CPU tests)."""
import numpy as np

from cognitive_vln.pipeline.material_risk import (
    MATERIAL_PROMPTS, active_material_prompts, reflection_surface_types, risk_proposal,
)
from cognitive_vln.pipeline.point_landmarks import POINT_MODE,point_from_mask,merge_point_observations
from cognitive_vln.pipeline.object_fusion import DEFAULT_POLICY,supported
from cognitive_vln.semantic.landmark_mapping import fixed_landmark_prompts
from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS

CAM={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
     "fx":80.,"fy":80.,"cx":49.5,"cy":49.5,"width":100,"height":100}

def test_material_prompts_keep_canonical_vocabulary():
    from cognitive_vln.semantic.navigation_attachment_policy import ATTRIBUTE_ONLY_PROMPTS
    base=set(BASE_OBJECTS)-ATTRIBUTE_ONLY_PROMPTS
    active=active_material_prompts(base)
    assert base<=set(fixed_landmark_prompts())
    assert not ATTRIBUTE_ONLY_PROMPTS & set(fixed_landmark_prompts())
    assert "glass picture frame" not in fixed_landmark_prompts()
    assert "glass picture frame" in fixed_landmark_prompts(include_attribute_only=True)
    assert "glass table" in active and "glass cabinet" in active
    assert all(v[0] in BASE_OBJECTS for v in active.values())
    row=risk_proposal({"category":"unlabeled","proposal_hint":"cabinet",
                       "proposal_alternatives":[{"category":"glass cabinet"}]},BASE_OBJECTS)
    assert row["material_hint"]=="glass" and row["surface_risk_profile"]=="vertical"
    assert row["proposal_hint"]=="cabinet"
    unrelated=risk_proposal({"proposal_hint":"table",
                             "proposal_alternatives":[{"category":"glass bottle"}]},BASE_OBJECTS)
    assert unrelated.get("material_hint")=="unknown" and not unrelated.get("material_prompt")
    assert risk_proposal({"proposal_hint":"mirror"},BASE_OBJECTS)["surface_risk_profile"]=="vertical"

def test_reflection_surfaces_include_all_glass_without_transferring_material():
    for prompt, (_, material, _) in MATERIAL_PROMPTS.items():
        if material == "glass":
            assert "glass" in reflection_surface_types({"proposal_hint": prompt})
    for label in ("glass", "glass partition", "aquarium", "drinking glass"):
        assert "glass" in reflection_surface_types({"category": label})
    assert reflection_surface_types({"category": "cabinet", "material_hint": "glass"}) == ["glass"]
    assert reflection_surface_types({"category": "tv"}) == ["television"]
    assert reflection_surface_types({"proposal_hint": "computer monitor"}) == ["monitor"]
    assert reflection_surface_types({"category": "stainless steel refrigerator"}) == ["specular"]
    for label in ("cabinet", "television stand", "blind", "transparent plastic jar", "eyeglasses"):
        assert not reflection_surface_types({"category": label})
    for field in ("proposal_alternatives", "alternative_categories"):
        row = risk_proposal({"category": "table", field: [{"category": "glass bottle"}]}, BASE_OBJECTS)
        assert row[field][0]["category"] == "bottle"
        assert row["reflection_surface_types"] == ["glass"]
        assert row["material_hint"] == "unknown"


def test_background_only_keeps_approximate_mask_point():
    depth=np.full((100,100),3.,np.float32)
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is not None and abs(point[2]+3.)<1e-6
    assert audit["point_reason"]=="approximate_mask_depth"


def test_single_foreground_pixel_and_missing_local_reference():
    depth=np.full((100,100),3.,np.float32)
    depth[30:70,30:70]=0.
    depth[37,37]=2.
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is not None and abs(point[2]+2.)<1e-6
    assert audit["point_reason"]=="approximate_sparse_foreground"
    depth[:]=np.nan
    depth[37,37]=2.
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is not None and abs(point[2]+2.)<1e-6
    assert audit["point_reason"]=="approximate_mask_depth"


def test_missing_mask_depth_uses_nearby_return_but_not_distant_pixels():
    depth=np.full((100,100),3.,np.float32)
    depth[30:70,30:70]=0.
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is not None and abs(point[2]+3.)<1e-6
    assert audit["point_reason"]=="approximate_neighbor_depth"
    depth[20:80,20:80]=0.
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is None and audit["point_reason"]=="no_local_measured_depth"


def test_sparse_foreground_returns_one_point_not_a_surface():
    depth=np.full((100,100),3.,np.float32)
    depth[30:70,30:70]=0.
    depth[36:40,36:40]=2.
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is not None and abs(point[2]+2.)<1e-6
    assert audit["point_depth_pixels"]==16
    assert not supported({"localization_mode":POINT_MODE,"center_xyz":point,
        "bounds_xyz":None,"mask_pixels":len(u),"depth_supported_pixels":0},DEFAULT_POLICY)


def _row(ref, point, label="table"):
    return {"localization_mode":POINT_MODE,"position":point,"category":"unlabeled",
            "attributes":[{"frame":ref,"values":{"category":"unlabeled","proposal_hint":label,
                "center_xyz":point,"confidence":.8,"localization_mode":POINT_MODE}}],
            "views":[ref],"evidence_refs":[ref],"anchors":[],"confidence":.8}


def test_point_identity_does_not_merge_covisible_or_unlocalized():
    rows={"a":_row("f0:front",[0,1,0]),"b":_row("f0:front",[.1,1,0]),
          "c":_row("f1:front",None),"d":_row("f2:front",[.08,1,0]),
          "e":_row("f3:front",[3,1,0]),"f":_row("f4:front",[3.1,1,0])}
    report=merge_point_observations(rows,DEFAULT_POLICY)
    assert set(rows)=={"a","b","c","d","e"}
    assert report["landmarks"]==5 and report["view_only"]==1
    assert len(rows["e"]["views"])==2


def test_visual_evidence_without_depth_is_reviewable():
    from cognitive_vln.semantic.instance_labeler import representative_observations
    row=_row("f0:front",None)
    row["attributes"][0]["values"].update(polygon=[[.2,.2],[.4,.2],[.4,.4],[.2,.4]],
                                        depth_supported_pixels=0,mask_pixels=100)
    assert representative_observations(row)==[("f0:front",row["attributes"][0]["values"]["polygon"])]


def test_world_requires_local_depth_for_glass_and_skips_surface():
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.semantic.landmark_mapping import mark_fixed_proposals
    world=World("test",{"cell_m":.1,"floor_bin_m":.48},{"radius_m":.1})
    row={"category":"unlabeled","proposal_hint":"glass table","proposal_source":"text",
         "polygon":[[.3,.3],[.7,.3],[.7,.7],[.3,.7]],"confidence":.9}
    response=mark_fixed_proposals({"detections":[row]})
    depth=np.zeros((100,100),np.float32)
    rejected=world.detect(response,"f0:front",depth,CAM,None,rgb_size=(100,100))
    assert not world.entities
    assert rejected["rejected"][0]["reason"]=="point_localization_no_depth"
    depth[:]=3.
    depth[30:70,30:70]=0.
    world.detect(response,"f1:front",depth,CAM,None,rgb_size=(100,100))
    assert len(world.entities)==1
    obj=next(iter(world.entities.values()))
    assert obj["localization_mode"]==POINT_MODE and obj["position"] is not None
    assert obj["attributes"][0]["values"]["bounds_xyz"] is None
    from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
    report=consolidate_mask_graph(world.entities,world.object_policy)
    assert report["observations"]==0 and report["point_landmarks"]["view_only"]==0


def test_ordinary_object_keeps_measured_surface_path():
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.semantic.landmark_mapping import mark_fixed_proposals
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD
    world=World("test",{"cell_m":.1,"floor_bin_m":.48},{"radius_m":.1})
    row={"category":"unlabeled","proposal_hint":"bed","proposal_source":"text",
         "polygon":[[.3,.3],[.7,.3],[.7,.7],[.3,.7]],"confidence":.9}
    response=mark_fixed_proposals({"detections":[row]})
    world.detect(response,"f0:front",np.full((100,100),2.,np.float32),CAM,None,rgb_size=(100,100))
    assert len(world.entities)==1
    obj=next(iter(world.entities.values()))
    assert obj.get("localization_mode") is None and obj["position"] is not None
    assert obj["attributes"][0]["values"][GRAPH_FIELD]


def test_point_only_map_target_has_existing_approach_node():
    from cognitive_vln.semantic.map import make_entity
    class Observer:
        nodes={"n0":{"position":[0.,0.,0.],"floor":"f0","adjacent":["n0>n1"]}}
        def viewpoint(self, ref, location):
            return {"node":"n0","frame":ref,"bearing_deg":0.}
        def visible_approaches(self, *args):
            raise AssertionError("point landmarks must not enter the measured approach planner")
    raw=_row("f0:front",None)
    out=make_entity("p0","table","table",[],None,raw["views"],Observer(),
                    "confirmed","sam31_view_only",.9,detections=raw["attributes"])
    assert out["position"] is None and out["localization_quality"]=="view_only"
    assert out["targets"][0]["kind"]=="near_landmark"
    assert out["targets"][0]["approach_quality"]=="near"
    assert out["targets"][0]["requires_visual_confirmation"]
    assert "approach_range_m" not in out["targets"][0]
    assert out["anchor"]=="n0"


def test_point_approach_reuses_closest_safe_same_region_node():
    from cognitive_vln.semantic.approach_refine import point_approach
    def station(x, region, floor="f0", **attrs):
        return {"position":[x,0.,0.],"floor":floor,"regions":[region],
                "adjacent":["edge"],"navigation_attributes":attrs}
    nodes={"view":station(0.,"r0"),"close":station(1.,"r0"),
           "blocked":station(1.1,"r0"),"other_room":station(1.2,"r1"),
           "other_floor":station(1.2,"r0","f1"),
           "no_stop":station(1.2,"r0",can_stop=False)}
    views=[{"node":"view","frame":"f0:front"}]
    t=point_approach(nodes,views,[1.2,1.,0.],region="r0",safe=lambda n:n!="blocked")
    assert len(t)==1 and t[0]["node"]=="close"
    assert t[0]["requires_visual_confirmation"]
    assert point_approach(nodes,views,None,region="r0")[0]["node"]=="view"


def test_glass_space_dedup_only_explicit_glass_same_floor():
    from cognitive_vln.pipeline.point_landmarks import merge_glass_point_spaces
    def glass(ref, point=None):
        row=_row(ref,point)
        row["attributes"][0]["values"]["material_hint"]="glass"
        return row
    rows={"a":glass("f0:front"),"b":glass("f1:front"),"c":glass("f2:front"),
          "d":glass("f3:front"),"ordinary":_row("f1:front",None)}
    frames={f"f{i}":{"pose":{"position":p}} for i,p in enumerate(
        ([.2,0,.2],[.8,0,.8],[4.2,0,.2],[.2,3.,.2]))}
    nodes={str(i):{"position":v["pose"]["position"],"floor":"upper" if i=="f3" else "ground",
                    "adjacent":["edge"]} for i,v in frames.items()}
    audit=merge_glass_point_spaces(rows,DEFAULT_POLICY,frames,nodes)
    assert audit["removed"]==1 and set(rows)=={"a","c","d","ordinary"}
    assert rows["a"]["views"]==["f0:front","f1:front"]
    assert rows["a"]["position"] is None


def test_point_approach_without_registered_view_uses_safe_pose_or_region():
    from cognitive_vln.semantic.approach_refine import point_approach
    def node(x,y,region,**attrs):
        return {"position":[x,y,0.],"floor":"f0" if y==0 else "f1","regions":[region],
                "adjacent":["edge"],"navigation_attributes":attrs}
    nodes={"blocked":node(0.,0.,"r0",can_stop=False),
           "far":node(4.,0.,"r0"),"up":node(0.,3.,"r1")}
    poses=[("f0:front",[0.,0.,0.])]
    t=point_approach(nodes,[],[0.,1.,0.],region="r0",poses=poses)
    assert t[0]["node"]=="far" and t[0]["outside_preferred_radius"]
    assert t[0]["visibility_method"]=="approximate_point_proximity"
    t=point_approach(nodes,[],None,poses=poses)
    assert t[0]["node"]=="far" and t[0]["visibility_method"]=="recorded_pose_safe_fallback"
    assert not point_approach(nodes,[],None,poses=poses,safe=lambda n:n=="up")


def test_glass_final_distance_dedup_does_not_collapse_a_large_room():
    from cognitive_vln.semantic.approach_refine import deduplicate_glass_regions
    def row(ref,region,point,glass=True):
        raw=_row(ref,point)
        if glass:
            raw["attributes"][0]["values"]["material_hint"]="glass"
        return {"localization_mode":POINT_MODE if glass else None,
                "category":"table","region":region,"status":"confirmed","position":point,
                "evidence_refs":[ref],"views":[],
                "detections":raw["attributes"]}
    entities={"a":row("f0:front","r0",[0.,1.,0.]),
              "b":row("f1:front","r0",[2.,1.,0.]),
              "c":row("f2:front","r0",[4.,1.,0.]),
              "d":row("f3:front","upper",[0.,4.,0.]),
              "normal":row("f4:front","r0",[.1,1.,0.],False)}
    data={"semantic":{"entities":entities,"regions":{"r0":{"floor":"ground"},"upper":{"floor":"up"}}}}
    assert len(deduplicate_glass_regions(data))==1
    assert set(entities)=={"a","c","d","normal"}
    assert entities["a"]["evidence_refs"]==["f0:front","f1:front"]
    assert not deduplicate_glass_regions(data)  # no chaining through b


def test_glass_pre_review_distance_crosses_grid_boundary_and_does_not_chain():
    from cognitive_vln.pipeline.point_landmarks import merge_glass_point_spaces
    rows={eid:_row(f"f{i}:front",point) for i,(eid,point) in enumerate(
        (("a",[1.9,1.,0.]),("b",[4.9,1.,0.]),("c",[7.,1.,0.])))}
    for row in rows.values():
        row["attributes"][0]["values"]["material_hint"]="glass"
    frames={f"f{i}":{"pose":{"position":[x,0.,0.]}} for i,x in enumerate((1.9,4.9,7.))}
    nodes={key:{"position":f["pose"]["position"],"floor":"ground","adjacent":["edge"]}
           for key,f in frames.items()}
    report=merge_glass_point_spaces(rows,DEFAULT_POLICY,frames,nodes)
    assert report["max_distance_m"]==3.0 and report["removed"]==1
    assert set(rows)=={"a","c"}
    assert not merge_glass_point_spaces(rows,DEFAULT_POLICY,frames,nodes)["removed"]


def test_glass_view_only_distance_uses_observation_pose_not_room():
    from cognitive_vln.semantic.approach_refine import deduplicate_glass_regions
    entities={}
    frames={}
    nodes={}
    for i,x in enumerate((0.,2.,6.)):
        eid=str(i)
        ref=f"f{i}:front"
        raw=_row(ref,None)
        raw["attributes"][0]["values"]["material_hint"]="glass"
        entities[eid]={"localization_mode":POINT_MODE,"category":"table","region":"large",
                       "status":"confirmed","position":None,"evidence_refs":[ref],
                       "views":[{"node":eid,"frame":ref}],"detections":raw["attributes"]}
        frames[f"f{i}"]={"pose":{"position":[x,0.,0.]}}
        nodes[eid]={"position":[x,0.,0.],"floor":"ground","adjacent":["edge"]}
    data={"semantic":{"entities":entities,"regions":{"large":{"floor":"ground"}}},
          "frames":frames,"geometry":{"nodes":nodes}}
    assert len(deduplicate_glass_regions(data))==1
    assert set(entities)=={"0","2"} and entities["0"]["position"] is None
    assert not deduplicate_glass_regions(data)


def test_directional_approaches_remove_outer_layer_not_other_sides():
    from cognitive_vln.semantic.compact_map import compact_navigation_map
    nodes={k:{"position":p,"floor":"f0"} for k,p in {
        "inner_e":[1.,0.,0.],"outer_e":[2.,0.,.15],"north":[0.,0.,1.],
        "south":[0.,0.,-1.],"west":[-1.,0.,0.]}.items()}
    targets=[{"node":n,"kind":"near_landmark"} for n in nodes]
    obj = dict(position=[0., 1., 0.], targets=targets)
    data = dict(geometry=dict(nodes=nodes, edges={}), decision_graph=dict(nodes=[], edges={}),
                semantic=dict(entities={"x":obj}, regions={}))
    kept = compact_navigation_map(data)["semantic"]["entities"]["x"]["targets"]
    assert {t["node"] for t in kept}=={
        "inner_e","north","south","west"}


def test_glass_space_real_unlabeled_category_uses_distinct_material_hints():
    from cognitive_vln.pipeline.point_landmarks import glass_point_category
    from cognitive_vln.sam31_detector import UNLABELED
    a=_row("f0:front",None,"table")
    a["category"]=UNLABELED
    a["attributes"][0]["values"].update(category=UNLABELED,material_hint="glass")
    b=_row("f0:front",None,"vase")
    b["category"]=UNLABELED
    b["attributes"][0]["values"].update(category=UNLABELED,material_hint="glass")
    assert glass_point_category(a)=="table"
    assert glass_point_category(b)=="vase"


def _point_candidate(hint, depth):
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.sam31_detector import UNLABELED
    from cognitive_vln.semantic.landmark_mapping import mark_fixed_proposals

    world = World("test", {"cell_m": .1, "floor_bin_m": .48}, {"radius_m": .1})
    item = {"category": UNLABELED, "proposal_hint": hint, "proposal_source": "text",
            "polygon": [[.3,.3],[.7,.3],[.7,.7],[.3,.7]], "confidence": .9}
    inputs = mark_fixed_proposals({"detections": [item]})
    report = world.detect(inputs, "f0:front", depth, CAM, None, rgb_size=(100,100))
    return world, report


def test_shape_risk_cannot_bypass_surface_admission():
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD

    for hint in ("blind", "curtain", "light fixture", "table", "cabinet", "plate", "stainless steel sink"):
        depth = np.full((100,100), 3., np.float32)
        depth[25:75,25:75] = 0.
        depth[45,45] = 2.
        world, report = _point_candidate(hint, depth)
        assert not world.entities
        assert report["rejected"][0]["reason"] == "insufficient_resolved_surface"
        assert not world.sam31_range_counts["semantic_point_only"]
        depth[:] = 2.
        world, _ = _point_candidate(hint, depth)
        row = next(iter(world.entities.values()))
        assert "localization_mode" not in row
        assert row["attributes"][0]["values"][GRAPH_FIELD]


def _review_candidate(tmp_path, hint, category, depth):
    from cognitive_vln.semantic.instance_labeler import apply_labels
    from cognitive_vln.semantic.mixed_instance_recovery import file_record
    from copy import deepcopy

    world, _ = _point_candidate(hint, depth)
    row = next(iter(world.entities.values()))
    assert row["localization_mode"] == POINT_MODE
    original = deepcopy(row)
    ref = "f0:front"
    path = tmp_path / "depth.npy"
    np.save(path, depth)
    frozen = {"instances": {"s": row},
              "metadata": {"object_policy": world.object_policy, "range_report": world.sam31_range_report()},
              "recovery_views": {ref: {"camera": CAM, "depth": file_record(path)}}}
    audit = {"model": "test", "objects": {"s": {"status": "confirmed", "category": category,
                                                 "evidence_refs": [ref], "review_stage": "gpt"}}}
    active = apply_labels(frozen, audit)
    assert row == original
    return active


def test_review_reprojects_only_real_surfaces_after_category_correction(tmp_path):
    from cognitive_vln.pipeline.surface_voxels import FIELD, GRAPH_FIELD

    depth = np.full((100,100), 2., np.float32)
    for hint, category in (("aquarium","painting"), ("glass aquarium","picture"),
                           ("transparent shower curtain","screen"), ("transparent shower curtain","curtain")):
        row = _review_candidate(tmp_path, hint, category, depth)["s"]
        assert row["category"] == category and "localization_mode" not in row
        v = row["attributes"][0]["values"]
        assert "localization_mode" not in v and "material_hint" not in v
        assert v[FIELD] and v[GRAPH_FIELD] and supported(v, DEFAULT_POLICY)
        assert v["depth_quality"]["method"] == "local_surface_quality"
        assert row["position"] is not None
    depth[25:75,25:75] = 0.
    depth[45,45] = 2.
    assert not _review_candidate(tmp_path, "glass aquarium", "picture", depth)


def test_review_retains_eligible_points_only(tmp_path):
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD

    depth = np.full((100,100), 2., np.float32)
    for hint, category in (("glass cabinet","mirror"), ("mirror","mirror"), ("glass table","coffee table"),
                           ("transparent shower curtain","shower curtain"), ("aquarium","aquarium")):
        row = _review_candidate(tmp_path, hint, category, depth)["s"]
        assert row["localization_mode"] == POINT_MODE
        assert row["category"] == category
        assert GRAPH_FIELD not in row["attributes"][0]["values"]
