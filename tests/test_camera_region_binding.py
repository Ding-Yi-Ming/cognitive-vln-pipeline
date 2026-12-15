import numpy as np
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.camera_region_binding import bind_camera_views

def test_live_habitat_camera_retains_intrinsics_before_frame_reload(tmp_path):
    import json
    from types import SimpleNamespace
    from cognitive_vln.habitat import Habitat
    from cognitive_vln.mapping.room_exploration import room_context
    from cognitive_vln.semantic.evidence_registry import evidence_registry

    sim = Habitat.__new__(Habitat)
    sim.depth_width = sim.depth_height = 256
    sim.depth_focal = sim.depth_width / (2 * np.tan(np.radians(90) / 2))
    sensor = SimpleNamespace(position=np.array([0., 1.25, 0.]), rotation=np.array([0., 0., 0., 1.]))
    sim.to_coeffs = np.asarray
    sim.agent = SimpleNamespace(get_state=lambda: SimpleNamespace(sensor_states={"depth": sensor}))
    (tmp_path / "front.jpg").write_bytes(b"rgb")
    (tmp_path / "front.npz").write_bytes(b"depth")
    view = {"camera": sim.camera(), "rgb": "front.jpg", "depth": "front.npz"}
    frames = {"f": {"views": {"front": view}}}
    live = evidence_registry(frames, root=tmp_path)
    assert live == evidence_registry(json.loads(json.dumps(frames)), root=tmp_path)
    state = {"run_id": "test", "evidence_index": live, "knowledge_gaps": {}}
    ctx = room_context(state, {"task": "t", "frame": "f"}, ["f:front"])
    assert ctx["room_candidate_evidence"] == ["f:front"]

def test_camera_origins_not_frame_anchor():
    nav=np.ones((4,2),dtype=bool)
    floor=Floor(0,0.,.5,(0,0),nav,~nav,nav.astype(float),nav)
    nodes={"a":{"cell":[0,0]},"b":{"cell":[3,0]}}
    regions={"dining":{"floor":0,"cells":[[x,z] for x in (0,1) for z in (0,1)],"nodes":["a"]},
             "foyer":{"floor":0,"cells":[[x,z] for x in (2,3) for z in (0,1)],"nodes":["b"]}}
    def view(x):
        return {"rgb":"rgb.jpg","camera":{"position":[x,1.25,.25],"rotation_xyzw":[0,0,0,1],"fx":10.,"fy":10.,"cx":10.,"cy":10.,"width":21,"height":21}}
    frames={"f":{"pose":{"position":[.25,0,.25],"rotation_xyzw":[0,0,0,1]},
                 "views":{"front":view(.25),"right":view(1.75),"boundary":view(1.),"missing":{"rgb":"rgb.jpg"}}}}
    rows=bind_camera_views(frames,[floor],regions,nodes)
    assert rows["f:front"]["camera_region"]=="dining"
    assert rows["f:right"]["camera_region"]=="foyer"
    assert rows["f:right"]["geometry_anchor_node"]=="b"
    assert rows["f:boundary"]["binding_status"]=="ambiguous"
    assert rows["f:missing"]["binding_status"]=="missing_camera_pose"
    assert rows["f:missing"]["geometry_anchor_node"] is None

def test_historical_pose_missing_intrinsics_and_anchor_are_not_region_seeds():
    from cognitive_vln.semantic.camera_region_binding import CameraViewIndex
    nav=np.ones((8,2),dtype=bool)
    floor=Floor(0,0.,.5,(0,0),nav,~nav,nav.astype(float),nav)
    nodes={"a":{"cell":[0,0]}}
    regions={"r":{"floor":0,"cells":[[x,z] for x in range(8) for z in range(2)],"nodes":["a"]}}
    camera={"position":[3.25,1.25,.25],"rotation_xyzw":[0,0,0,1],"fx":10.,"fy":10.,
            "cx":10.,"cy":10.,"width":21,"height":21}
    frames={"f":{"pose":{"position":[3.25,0,.25],"rotation_xyzw":[0,0,0,1]},
        "views":{"front":{"rgb":"rgb.jpg","camera":camera},
                 "bad":{"rgb":"bad.jpg","camera":{**camera,"fx":0}},
                 "original":{"rgb":"history.jpg","camera":camera,"source":"matterport3d_original_rgbd"}}}}
    rows=bind_camera_views(frames,[floor],regions,nodes)
    assert rows["f:front"]["binding_status"]=="no_safe_anchor"
    assert rows["f:bad"]["binding_status"]=="invalid_camera_intrinsics"
    assert rows["f:original"]["camera_pose_world"] is None
    assert rows["f:original"]["binding_status"]=="original_photo_not_spatial_evidence"
    assert not CameraViewIndex(rows)
