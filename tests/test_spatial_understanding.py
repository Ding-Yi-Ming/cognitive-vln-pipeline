from cognitive_vln.semantic.spatial_understanding import PROMPT

def test_joint_prompt_uses_program_leaf_ids_and_separate_validators():
    assert "scope_0000.r001" in PROMPT
    assert "threshold_pixels" in PROMPT
    assert "portal_allowed_refs" in PROMPT
    assert "Do not assert traversability or motion" in PROMPT

def test_measured_threshold_position_is_not_a_model_coordinate():
    import numpy as np
    from cognitive_vln.mapping.geometry import Floor
    from cognitive_vln.semantic.spatial_understanding import derive_portal_position
    nav=np.ones((10,10),dtype=bool)
    floor=Floor(0,0.,.5,(-5,-6),nav,~nav,nav.astype(float),nav)
    cam={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
         "fx":10.,"fy":10.,"cx":10.,"cy":10.,"width":21,"height":21}
    views={"a":(0,"a",None,cam,["r1"]),"b":(0,"b",None,{**cam,"position":[.2,1.,0.]},["r2"])}
    pixels={"a":[.5,.75],"b":[.45,.75]}
    settings={"tolerance":.35,"depth_tolerance_m":.20}
    cell,point,error=derive_portal_position(pixels,views,lambda _:np.full((21,21),2.),floor,settings)
    assert error is None and np.allclose(point,[0.,0.,-2.])
    assert cell==[5,2]
    assert derive_portal_position({},views,lambda _:None,floor,settings)[0] is None
