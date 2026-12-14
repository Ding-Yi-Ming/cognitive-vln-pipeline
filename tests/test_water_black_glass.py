"""CPU-only regression guards for the end-to-end mapping safety changes."""
from math import sqrt

import numpy as np

from cognitive_vln.mapping.black_void import scan_hole_mask, footprint
from cognitive_vln.mapping.geometry import Fusion
from cognitive_vln.mapping.black_void import replay_black_void
from cognitive_vln.mapping.geometry_repair import WATER_REVIEW, validate_choice, replay
from cognitive_vln.semantic.landmark_mapping import mark_fixed_proposals, fixed_landmark_prompts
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
    row=mark_fixed_proposals({"detections":[item]})["detections"][0]
    assert row["material_hint"]=="glass"
    assert row["proposal_hint"]=="coffee table"
    assert "glass table" in fixed_landmark_prompts()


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


def test_black_and_zero_depth_must_form_a_large_joint_component():
    rgb=np.zeros((100,100,3),np.uint8)
    depth=np.full((100,100),1.25,np.float32)
    depth[::4,::4]=0
    assert not scan_hole_mask(rgb,depth.shape,depth==0).any()
    assert footprint(rgb,depth,CAM,FOOT,.1,10)==[]
    for invalid in (np.nan,10.,.05):
        depth[:]=1.25
        depth[20:80,20:80]=invalid
        assert footprint(rgb,depth,CAM,FOOT,.1,10)==[]
    depth[20:80,20:80]=0
    assert footprint(rgb,depth,CAM,FOOT,.1,10)


def test_checkpoint_preserves_source_bound_water_votes():
    from cognitive_vln.mapping.fusion_checkpoint import payload, restore_payload
    cfg={"mapping":{"cell_m":.1,"safety_margin_m":0.,"max_depth_m":10.},
         "sensors":{"radius_m":.1,"agent_height_m":1.5}}
    f=Fusion(.1,.1,0.,10.,1.5)
    cell=(2,3)
    layer=f.floor(0)["id"]
    ref="f00000:front"
    f.hazards.votes[layer]["water"][cell][ref]=(0.,1.25,0.)
    f.hazards.strong_water_votes.add((layer,"water",cell,ref))
    f.hazards.confirm_water_review(layer,"water",cell,[ref])
    restored=restore_payload(cfg,payload(f))
    assert restored.hazards.strong_water_votes==f.hazards.strong_water_votes
    assert restored.hazards.reviewed_water_confirmations==f.hazards.reviewed_water_confirmations
    assert restored.hazards.water_confirmed(layer,"water",cell,
        restored.hazards.active_votes(layer,"water")[cell])
