import numpy as np
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.camera_region_binding import bind_camera_views

def test_camera_origins_not_frame_anchor():
    nav=np.ones((4,2),dtype=bool)
    floor=Floor(0,0.,.5,(0,0),nav,~nav,nav.astype(float),nav)
    nodes={"a":{"cell":[0,0]},"b":{"cell":[3,0]}}
    regions={"dining":{"floor":0,"cells":[[x,z] for x in (0,1) for z in (0,1)],"nodes":["a"]},
             "foyer":{"floor":0,"cells":[[x,z] for x in (2,3) for z in (0,1)],"nodes":["b"]}}
    def view(x):
        return {"rgb":"rgb.jpg","camera":{"position":[x,1.25,.25],"rotation_xyzw":[0,0,0,1]}}
    frames={"f":{"pose":{"position":[.25,0,.25],"rotation_xyzw":[0,0,0,1]},
                 "views":{"front":view(.25),"right":view(1.75),"boundary":view(1.),"missing":{"rgb":"rgb.jpg"}}}}
    rows=bind_camera_views(frames,[floor],regions,nodes)
    assert rows["f:front"]["camera_region"]=="dining"
    assert rows["f:right"]["camera_region"]=="foyer"
    assert rows["f:right"]["geometry_anchor_node"]=="b"
    assert rows["f:boundary"]["binding_status"]=="ambiguous"
    assert rows["f:missing"]["binding_status"]=="missing_camera_pose"
    assert rows["f:missing"]["geometry_anchor_node"] is None
