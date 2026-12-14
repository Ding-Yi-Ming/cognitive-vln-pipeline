from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from cognitive_vln.mapping.global_photo_selection import (
    pair_support, projected_support, refine_global_selection)
from cognitive_vln.mapping.original_photos import semantic_frames


def camera(x=0.,pitch=0.):
    return {"position":[x,0.,0.],"rotation_xyzw":Rotation.from_euler(
            "x",pitch,degrees=True).as_quat().tolist(),
            "width":64,"height":64,"fx":40.,"fy":40.,"cx":31.5,"cy":31.5}


def test_depth_projection_recovers_displaced_surface_but_rejects_occlusion():
    pts=np.array([[0.,0.,-2.]])
    depth=np.full((64,64),2.08)
    assert projected_support(pts,camera(),depth,.15,10.).tolist()==[0]
    assert not len(projected_support(pts,camera(),depth*.5,.15,10.))


def test_independence_uses_actual_camera_rays():
    pts=np.array([[0.,0.,-2.]])
    ids=[np.array([0],np.int32) for _ in range(3)]
    count,pairs=pair_support(pts,ids,[np.array([0.,0.,0.]),
        np.array([0.,0.,0.]),np.array([1.,0.,0.])],15.)
    assert count.tolist()==[2]
    assert len(pairs[0])==1 and len(pairs[2])==2


def fixture(tmp):
    def record(stem,depth,rgb,cam,original=False):
        np.save(tmp/(stem+".npy"),depth)
        Image.fromarray(rgb).save(tmp/(stem+".png"))
        result={"camera":cam,"rgb":stem+".png","depth":stem+".npy"}
        if original:
            result.update(source="matterport3d_original_rgbd",photo_id=stem,
                selection_protocol="online_original_first_h3_v1",matched_simulator_view="front")
        return result
    d=np.full((64,64),2.,np.float32)
    rgb=np.full((64,64,3),100,np.uint8)
    def frame(stem,x=0.,native=True,weak=False):
        c=camera(x)
        row={"id":stem,"views":{"front":record(stem,d,rgb,c)},
             "semantic_acquisition":{"front":{"selected":True,"reason":"weighted_coverage_gain"}},
             "original_views":{},"original_acquisition":{}}
        if native:
            nd=np.zeros_like(d) if weak else d
            row["original_views"]["front"]=record(stem+"_real",nd,rgb,c,True)
            row["original_acquisition"]["front"]={"selected":True,
                "reason":"rgb_only_novel" if weak else "weighted_coverage_gain"}
        return row
    return frame


def test_global_culls_cross_window_duplicates_and_keeps_raw_ledger(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0"),frame("f1"),frame("f2",x=10.,native=False)]
    result=refine_global_selection(rows,tmp_path,{},np.load)
    assert result["before_counts"]["total"]==5
    assert result["after_counts"]=={"original":1,"simulator":1,"total":2}
    assert result["surface_retained"]==1.
    assert all(f["semantic_acquisition"]["front"]["selected"] for f in rows)
    overlay=semantic_frames(rows)
    for f in rows:
        for name in f.get("semantic_global_selection",{}):
            assert not overlay[f["id"]]["semantic_acquisition"][name]["selected"]
    decisions=result["decisions"]
    assert all(decisions[w]["selected"] for d in decisions.values()
               for w in d.get("visual_witnesses",[]))


def test_weak_depth_original_never_culled_by_render(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0",weak=True),frame("f1",native=False)]
    result=refine_global_selection(rows,tmp_path,{},np.load)
    assert result["decisions"]["f0:original_front"]["selected"]
    assert result["after_counts"]["simulator"]>=1



def test_independent_sources_cull_both_domains_without_a_photo_quota(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0"),frame("f1")]
    mapping={"coverage_acquisition":{"independent_source_ledgers":True}}
    result=refine_global_selection(rows,tmp_path,mapping,np.load)
    assert result["after_counts"]=={"original":1,"simulator":1,"total":2}
    assert result["removed_counts"]=={"original":1,"simulator":1,"total":2}
    assert result["visual_witness_policy"]=="same_source_local_and_global"
    decisions=result["decisions"]
    for d in decisions.values():
        assert all(decisions[w]["source"]==d["source"] and decisions[w]["selected"]
                   for w in d.get("visual_witnesses",[]))


def test_local_visual_difference_blocks_global_redundancy(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0"),frame("f1",native=False)]
    # A small changed patch is invisible to the global 85% criterion, but
    # may correspond to an important object. The other domain is not proof.
    rgb=np.full((64,64,3),100,np.uint8)
    rgb[:12,:12]=255
    Image.fromarray(rgb).save(tmp_path/"f1.png")
    mapping={"coverage_acquisition":{"independent_source_ledgers":True}}
    result=refine_global_selection(rows,tmp_path,mapping,np.load)
    assert result["after_counts"]["simulator"]==2
    assert result["after_counts"]["original"]==1
    assert result["reasons"].get("local_visual_evidence_required",0)>=1


def test_partial_uniform_depth_hole_does_not_block_valid_depth_certificate(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0"),frame("f1")]
    for stem in ("f0","f1","f0_real","f1_real"):
        d=np.load(tmp_path/(stem+".npy"))
        d[:16,:16]=0
        np.save(tmp_path/(stem+".npy"),d)
    mapping={"coverage_acquisition":{"independent_source_ledgers":True},
             "global_photo_selection":{"valid_depth_visual_certificate":True}}
    result=refine_global_selection(rows,tmp_path,mapping,np.load)
    assert result["after_counts"]=={"original":1,"simulator":1,"total":2}
    assert result["surface_retained"]==1.


def test_textured_weak_patch_needs_same_domain_witness(tmp_path):
    frame=fixture(tmp_path)
    rows=[frame("f0"),frame("f1",native=False)]
    d=np.load(tmp_path/"f0.npy")
    d[:16,:16]=0
    np.save(tmp_path/"f0.npy",d)
    rgb=np.full((64,64,3),100,np.uint8)
    rgb[:8,:16]=255
    rgb[8:16,:16]=0
    Image.fromarray(rgb).save(tmp_path/"f0.png")
    mapping={"coverage_acquisition":{"independent_source_ledgers":True},
             "global_photo_selection":{"valid_depth_visual_certificate":True}}
    result=refine_global_selection(rows,tmp_path,mapping,np.load)
    assert result["decisions"]["f0:front"]["selected"]
