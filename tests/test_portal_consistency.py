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
