from pathlib import Path
from copy import deepcopy

from scripts.reselect_capture import prepare_frames


def test_restore_sparse_rgb_and_keep_aliases(tmp_path):
    (tmp_path/"depth.npz").write_bytes(b"depth unchanged")
    (tmp_path/"old.jpg").write_bytes(b"saved RGB")
    views={"front":{"camera":{},"depth":"depth.npz","rgb_role":"geometry_only"},
           "left":{"camera":{},"depth":"depth.npz","rgb":"old.jpg"}}
    frame={"id":"f0","pose":{},"episode_id":"e","views":views,"range_observations":[],
           "semantic_acquisition":{"front":{"selected":False}},
           "original_views":{"old":{}}}
    alias={**deepcopy(frame),"id":"f1","geometry_reused_from":"f0"}
    calls=[]
    class Renderer:
        def __init__(self,cfg,frames,capture,output,identity):
            self.output=output
            assert cfg["mapping"]["detector_rgb_resolution"]==224
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def path(self,frame,name,record):
            calls.append((frame["id"],name))
            self.output.mkdir(parents=True)
            p=self.output/"front.jpg"
            p.write_bytes(b"rendered")
            return p
    frames=[frame,alias]
    report=prepare_frames(frames,tmp_path,{"sensors":{"rgb_resolution":224},"mapping":{}},
                          {"scene_identity":{}},renderer=Renderer)
    assert report=={"rendered_rgb":1,"reused_rgb":1}
    assert calls==[("f0","front")]
    assert frame["views"]==alias["views"]
    assert "original_views" not in frame and "semantic_acquisition" not in alias
    assert frame["views"]["front"]["rgb_role"]=="replayed_candidate"
    assert (tmp_path/"depth.npz").read_bytes()==b"depth unchanged"
    assert (tmp_path/"old.jpg").read_bytes()==b"saved RGB"
