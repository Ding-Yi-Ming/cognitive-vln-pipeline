from pathlib import Path
from cognitive_vln.semantic.landmark_mapping import prepare_fixed_detection

class Images:
    def path(self,frame,view,record):return Path(record["rgb"])
    def archived_fallback(self,frame,view,record):return Path(record["rgb"])
    def __exit__(self,*args):pass

def test_fixed_detector_respects_h3_and_preserves_online_evidence(tmp_path):
    def record(name,role="raw_observation"):
        return {"rgb":name+".jpg","depth":name+".npy","rgb_role":role,"camera":{}}
    # Explicit H3 plans avoid legacy depth/keyframe evaluation in this fixture.
    frames={"f":{"id":"f","views":{"front":record("front"),"left":record("left"),
        "right":record("right"),"back":record("back","geometry_only")},
        "semantic_acquisition":{"front":{"selected":True,"reason":"h3"},
                                "left":{"selected":False,"reason":"h3"},
                                "right":{"selected":False,"reason":"h3"}}}}
    frames["f"]["views"]["front"]["semantic_replaced_by"]="native"
    paths=prepare_fixed_detection({"mapping":{"render_primary_instances":True}},
        frames,Images(),tmp_path,tmp_path,dense=False,
        depth_loader=lambda _: (_ for _ in ()).throw(AssertionError("unexpected depth replay")),
        forced_refs={"f:right"})
    assert set(paths)=={"f:front","f:right"}
