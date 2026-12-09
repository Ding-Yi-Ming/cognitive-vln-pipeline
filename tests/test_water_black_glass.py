"""CPU-only regression guards for the end-to-end mapping safety changes."""
from math import sqrt

import numpy as np

from cognitive_vln.v2.black_void import scan_hole_mask, footprint
from cognitive_vln.v2.geometry import Fusion
from cognitive_vln.v2.black_void import replay_black_void
from cognitive_vln.v2.geometry_repair import WATER_REVIEW, validate_choice, replay
from cognitive_vln.pipeline.transparent_surface import recover, material_hint, PROTOCOL
from cognitive_vln.pipeline.object_fusion import supported, DEFAULT_POLICY
from cognitive_vln.v3.landmark_mapping import mark_fixed_proposals, fixed_landmark_prompts
from cognitive_vln.io import digest

CAM={"position":[0.,1.25,0.],"rotation_xyzw":[-sqrt(.5),0.,0.,sqrt(.5)],
     "fx":60.,"fy":60.,"cx":49.5,"cy":49.5,"width":100,"height":100}
FOOT=[0.,0.,0.]


def test_large_black_hole_not_dark_measured_floor():
    rgb=np.full((100,100,3),180,np.uint8)
    rgb[20:80,20:80]=0
    assert scan_hole_mask(rgb,(100,100)).sum()==3600
    depth=np.full((100,100),1.25,np.float32)
    assert footprint(rgb,depth,CAM,FOOT,.1,10)==[]
    depth[20:80,20:80]=0
    cells=footprint(rgb,depth,CAM,FOOT,.1,10)
    assert cells
    fusion=Fusion()
    replay_black_void(fusion,{"pose":{"position":FOOT},"views":{"front":{}},
                             "black_void_regions":{"front":cells}},None,None)
    assert set(map(tuple,cells)) <= set(fusion.floor(0)["missing_ground"].region)


def test_small_black_patch_not_blocked():
    rgb=np.full((100,100,3),180,np.uint8)
    rgb[30:36,30:36]=0
    assert not scan_hole_mask(rgb,(100,100)).any()


def test_material_survives_duplicate_prompt():
    item={"category":"unlabeled","proposal_hint":"coffee table","proposal_source":"text",
          "proposal_alternatives":[{"category":"glass coffee table","confidence":.85}]}
    assert material_hint(item)=="glass coffee table"
    row=mark_fixed_proposals({"detections":[item]})["detections"][0]
    assert row["material_hint"]=="glass"
    assert row["proposal_hint"]=="coffee table"
    assert "glass table" in fixed_landmark_prompts()


def test_sparse_real_plane_without_background():
    depth=np.full((100,100),1.25,np.float32)
    mask=np.zeros_like(depth,bool);mask[25:75,25:75]=True
    depth[mask]=0
    depth[26:74:3,26:74:3]=.75
    v,u=np.nonzero(mask)
    keep,audit=recover(depth,v,u,depth[v,u]>0,CAM,10)
    assert keep is not None and keep.sum()<.25*len(u)
    assert np.all(depth[v[keep],u[keep]]==.75)
    assert abs(audit["plane_y"]-.5)<.01
    obs={"center_xyz":[0,.5,0],"bounds_xyz":[[-.2,.5,-.2],[.2,.5,.2]],
         "mask_pixels":len(u),"depth_supported_pixels":int(keep.sum()),
         "material_hint":"glass","depth_quality":audit}
    assert supported(obs,DEFAULT_POLICY)
    assert not supported({**obs,"material_hint":None},DEFAULT_POLICY)


def test_water_review_withdraws_only_shown_votes():
    f=Fusion()
    row=f.floor(0)
    cell=(2,3)
    refs=["f00000:front"]
    f.hazards.votes[row["id"]]["water"][cell]={"f00000:front":(0.,1.,0.),
                                                 "f00001:front":(1.,1.,0.)}
    kind=WATER_REVIEW
    record={"id":"R"+digest([row["id"],kind,[cell],refs])[:9],
            "kind":kind,"floor_id":row["id"],"cell_m":f.cell,
            "target_cells":[list(cell)],"evidence_refs":refs,
            "applied_cells":[{"cell":list(cell),"hazard_refs":{"water":refs}}],
            "status":"applied","verdict":"false_positive"}
    replay(f,record)
    assert list(f.hazards.active_votes(row["id"],"water")[cell])==["f00001:front"]
    assert f.hazards.blocks_cell(row["id"],cell)
