"""Risk routing and measured-only geometry guards (CPU tests)."""
import numpy as np

from cognitive_vln.pipeline.material_risk import active_material_prompts,risk_proposal
from cognitive_vln.pipeline.point_landmarks import POINT_MODE,point_from_mask,merge_point_observations
from cognitive_vln.pipeline.object_fusion import DEFAULT_POLICY,supported
from cognitive_vln.v3.landmark_mapping import fixed_landmark_prompts
from cognitive_vln.v2.object_vocabulary import BASE_OBJECTS

CAM={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
     "fx":80.,"fy":80.,"cx":49.5,"cy":49.5,"width":100,"height":100}

def test_material_prompts_keep_canonical_vocabulary():
    active=active_material_prompts(BASE_OBJECTS)
    assert set(BASE_OBJECTS)<=set(fixed_landmark_prompts())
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

def test_background_only_remains_visual_landmark():
    depth=np.full((100,100),3.,np.float32)
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    point,audit=point_from_mask(depth,v,u,depth[v,u]>0,CAM,10.)
    assert point is None
    assert audit["point_reason"]=="no_distinct_foreground"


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
    from cognitive_vln.v3.instance_labeler import representative_observations
    row=_row("f0:front",None)
    row["attributes"][0]["values"].update(polygon=[[.2,.2],[.4,.2],[.4,.4],[.2,.4]],
                                        depth_supported_pixels=0,mask_pixels=100)
    assert representative_observations(row)==[("f0:front",row["attributes"][0]["values"]["polygon"])]


def test_world_admits_glass_point_even_with_no_depth_and_skips_surface():
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.v3.landmark_mapping import mark_fixed_proposals
    world=World("test",{"cell_m":.1,"floor_bin_m":.48},{"radius_m":.1})
    row={"category":"unlabeled","proposal_hint":"glass table","proposal_source":"text",
         "polygon":[[.3,.3],[.7,.3],[.7,.7],[.3,.7]],"confidence":.9}
    response=mark_fixed_proposals({"detections":[row]})
    depth=np.zeros((100,100),np.float32)
    world.detect(response,"f0:front",depth,CAM,None,rgb_size=(100,100))
    assert len(world.entities)==1
    obj=next(iter(world.entities.values()))
    assert obj["localization_mode"]==POINT_MODE and obj["position"] is None
    assert obj["attributes"][0]["values"]["bounds_xyz"] is None
    from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
    report=consolidate_mask_graph(world.entities,world.object_policy)
    assert report["observations"]==0 and report["point_landmarks"]["view_only"]==1


def test_ordinary_object_keeps_measured_surface_path():
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.v3.landmark_mapping import mark_fixed_proposals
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
    from cognitive_vln.v3.map import make_entity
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
    from cognitive_vln.v3.approach_refine import point_approach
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
