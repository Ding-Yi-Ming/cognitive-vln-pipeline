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
