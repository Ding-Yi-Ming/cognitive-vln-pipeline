import numpy as np
from cognitive_vln.semantic.portal_consistency import threshold_check

def test_depth_and_distinct_pose_required():
    cam={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
         "fx":10.,"fy":10.,"cx":10.,"cy":10.,"width":21,"height":21}
    other={**cam,"position":[.2,1.,0.]}
    views={"a":(0,"a",None,cam,["r1"]),"b":(0,"b",None,other,["r2"])}
    record={"position":[0.,0.,-2.],"connections":["r1","r2"],"evidence_refs":["a","b"]}
    pixels={"a":[.5,.75],"b":[.45,.75]}
    depth=lambda ref:np.full((21,21),2.)
    assert threshold_check(record,pixels,views,depth)["binding_status"]=="candidate"
    views["b"]=(0,"b",None,cam,["r2"])
    assert threshold_check(record,pixels,views,depth)["binding_status"]=="needs_review"
    assert threshold_check(record,pixels,views,lambda ref:np.full((21,21),.5))["binding_status"]=="needs_review"

def test_pixel_residual_rejects_even_if_world_tolerance_is_large():
    cam={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
         "fx":100.,"fy":100.,"cx":100.,"cy":100.,"width":201,"height":201}
    other={**cam,"position":[.2,1.,0.]}
    views={"a":(0,"a",None,cam,["r1"]),"b":(0,"b",None,other,["r2"])}
    rec={"position":[0.,0.,-2.],"connections":["r1","r2"],"evidence_refs":["a","b"]}
    depth=lambda ref:np.full((201,201),2.)
    good={"a":[.5,.75],"b":[.45,.75]}
    assert threshold_check(rec,good,views,depth,pixel_tolerance_px=4)["binding_status"]=="candidate"
    bad={**good,"b":[.48,.75]}
    out=threshold_check(rec,bad,views,depth,tolerance=1.,pixel_tolerance_px=4)
    assert out["details"]["b"]["status"]=="pixel_projection_mismatch"
    assert out["image_geometry_consistency"]=="needs_review"

def test_local_depth_and_both_camera_sides_are_independent_gates():
    cam={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
         "fx":10.,"fy":10.,"cx":10.,"cy":10.,"width":21,"height":21}
    views={"a":(0,"a",None,cam,["r1"]),"b":(0,"b",None,{**cam,"position":[.2,1.,0.]},["r2"])}
    rec={"position":[0.,0.,-2.],"connections":["r1","r2"],"evidence_refs":["a","b"]}
    pixels={"a":[.5,.75],"b":[.45,.75]}
    def unstable(ref):
        depth=np.full((21,21),2.)
        if ref=="b": depth[14:17,8:11]=1.;depth[15,9]=2.
        return depth
    assert threshold_check(rec,pixels,views,unstable)["details"]["b"]["status"]=="unstable_local_depth"
    views["b"]=(*views["b"][:4],["r1"])
    out=threshold_check(rec,pixels,views,lambda _:np.full((21,21),2.))
    assert out["camera_side_consistency"]=="needs_review"
    assert out["image_geometry_consistency"]=="needs_review"
