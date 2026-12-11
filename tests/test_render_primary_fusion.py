from cognitive_vln.pipeline import mask_graph_fusion as fusion
from cognitive_vln.pipeline import point_landmarks


def test_source_split_preserves_render_inputs(monkeypatch):
    def row(ref):
        return {"source":"sam31_rgbd","attributes":[{"frame":ref}]}
    entities={"r":row("f0:front"),"n":row("f1:original_a")}
    calls=[]
    def cluster(group,policy):
        calls.append(set(group))
        return {"before":len(group),"after":len(group),"point_landmarks":{}}
    def glass(group,*args):
        return {"protocol":"test","max_distance_m":3,"groups":[],"removed":0}
    monkeypatch.setattr(fusion,"consolidate_mask_graph",cluster)
    monkeypatch.setattr(point_landmarks,"merge_glass_point_spaces",glass)
    report=fusion.consolidate_mapping_instances(entities,{}, {}, {},render_primary=True)
    assert calls==[{"r"},{"n"}]
    assert set(entities)=={"r","n"}
    assert report["source_counts"]=={"simulator":{"before":1,"after":1},"original":{"before":1,"after":1}}
