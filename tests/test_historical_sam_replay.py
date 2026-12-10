from scripts import replay_historical_sam as replay


def test_historical_selection_preserves_geometry_and_skips_aliases(monkeypatch):
    class Selector:
        cfg={"window_poses":2}
        def __init__(self,mapping): pass
        def select_panorama(self,views):
            return {ref:{"selected":i==0,"reason":"test"} for i,ref in enumerate(views)}
        def report(self): return {"protocol":"test"}
    monkeypatch.setattr(replay,"AdaptiveCoverageAcquisition",Selector)
    frames=[{"id":"f0","views":{"front":{"rgb":"a","depth":"b"}}},
            {"id":"f1","views":{"front":{"rgb":"a","depth":"b"}}},
            {"id":"f2","geometry_reused_from":"f1","views":{"front":{"rgb":"a","depth":"b"}}}]
    original=[dict(f["views"]) for f in frames]
    def source(_):
        yield "forward",{"f0:front":None}
        yield "task_end",{"f1:front":None}
    result=replay.select_historical_views(None,frames,{},view_source=source)
    assert result["counts"]=={"selected":1,"discarded":1}
    assert result["independent_input_views"]==2
    assert frames[0]["semantic_acquisition"]["front"]["selected"]
    assert not frames[1]["semantic_acquisition"]["front"]["selected"]
    assert not frames[2]["semantic_acquisition"]
    assert [f["views"] for f in frames]==original



def test_joint_replay_uses_original_priority_and_keeps_uncovered_simulator(tmp_path,monkeypatch):
    from collections import Counter
    import numpy as np
    from PIL import Image
    camera=lambda x:{"position":[x,0,0],"rotation_xyzw":[0,0,0,1],
                     "width":32,"height":32,"fx":16.,"fy":16.,"cx":15.5,"cy":15.5}
    rgb=np.zeros((32,32,3),np.uint8)
    depth=np.full((32,32),2.,np.float32)
    native=tmp_path/"native.jpg"
    Image.fromarray(rgb).save(native)
    class Photos:
        def __init__(self,*args):
            self.status="available"
            self.saved={}
            self.stats=Counter()
            self.rows=[{"camera":camera(0),"rgb":native}]
        def candidates(self,c,d,*,novel_only):
            return [{"photo_id":"native","index":0,"rank":(1,)}] if c["position"][0]==0 and not self.saved else []
        def depth(self,i):
            return depth
        def materialize(self,match,*,replace):
            assert not replace
            row={"photo_id":"native","source":"matterport3d_original_rgbd",
                 "rgb":"native.jpg","depth":"native.npz","camera":camera(0)}
            self.saved["native"]=row
            return dict(row)
        def report(self): return {}
    monkeypatch.setattr(replay,"OriginalPhotos",Photos)
    frames=[{"id":"f0","views":{"front":{"rgb":"a","depth":"b"}}},
            {"id":"f1","views":{"front":{"rgb":"c","depth":"d"}}}]
    def source(_):
        yield "forward",{"f0:front":(camera(0),depth,rgb)}
        yield "task_end",{"f1:front":(camera(10),depth,rgb)}
    report,originals=replay.select_joint_historical_views(
        tmp_path,frames,{},"test.glb",view_source=source)
    assert not frames[0]["semantic_acquisition"]["front"]["selected"]
    assert frames[1]["semantic_acquisition"]["front"]["selected"]
    assert len(frames[0]["original_views"])==1
    assert originals["planned_total_views"]==2
    assert report["simulator_surface_coverage"]==1.
    assert report["counts"]=={"discarded":1,"selected":1}
