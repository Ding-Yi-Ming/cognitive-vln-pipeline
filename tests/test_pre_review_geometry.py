import numpy as np
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface, decode_surface
from cognitive_vln.semantic.pre_review_geometry import measured_plan, merged_rows

def row(ref, shift=0, polygon=None):
    # Cell interiors avoid floating-point ambiguity at exact voxel edges.
    pts=np.array([[i*.025+shift+.01,.01,j*.025+.01] for i in range(12) for j in range(12)])
    return {"category":"unlabeled","position":[.15,0,.15],"views":[ref],
            "attributes":[{"frame":ref,"values":{GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M),
            "polygon":polygon or [[0,0],[.5,0],[.5,.5]],"confidence":.9}}]}

def setup(a,b):
    rows={"a":a,"b":b}
    labels={eid:{"proposed_category":"chair"} for eid in rows}
    pair={"target":"b","reference":"a","shared_voxels":144,
          "target_voxels":144,"reference_voxels":144,
          "target_surface_fraction":1.,"reference_surface_fraction":1.,"same_category":True}
    return rows,labels,{"p1":pair}

def test_pre_review_merges_measured_masks_before_semantics():
    rows,labels,pairs=setup(row("f001:front"),row("f002:front"))
    plans=measured_plan(rows,labels,pairs)
    assert set(plans)=={"b"}
    result=merged_rows(rows,plans)
    assert set(result)=={"a"}
    assert len(result["a"]["attributes"])==2
    assert len(rows["a"]["attributes"])==1

def test_pre_review_veto_cross_source_and_distinct_same_frame():
    for a,b in [(row("f001:front"),row("f002:original_a")),
                (row("f001:front"),row("f001:front",polygon=[[.5,.5],[.9,.5],[.9,.9]]))]:
        assert not measured_plan(*setup(a,b))
    rows,labels,pairs=setup(row("f001:front"),row("f002:front"))
    assert not measured_plan(rows,labels,pairs,blocked=[["a","b"]])

def test_pre_review_refuses_uncontained_mask_and_category_conflict():
    rows,labels,pairs=setup(row("f001:front"),row("f002:front",shift=.2))
    assert not measured_plan(rows,labels,pairs)
    rows,labels,pairs=setup(row("f001:front"),row("f002:front"))
    labels["b"]["proposed_category"]="lamp"
    assert not measured_plan(rows,labels,pairs)


def test_small_nested_core_fragment_uses_mask_inheritance_gate():
    rows,labels,pairs=setup(row("f001:front"),row("f002:front"))
    pair=pairs["p1"]
    # Simulate a much larger carrier; all actual donor masks must still
    # be contained by its measured surface.
    pair.update(reference_voxels=2000,reference_surface_fraction=144/2000,
                pre_review_nested=True)
    assert set(measured_plan(rows,labels,pairs))=={"b"}


def test_eighty_percent_premerge_keeps_only_supported_geometry():
    from cognitive_vln.semantic.pre_review_geometry import cells
    from cognitive_vln.pipeline.surface_voxels import voxel_centers
    a=row("f001:front")
    original=sorted(cells(a))
    # 80 of 100 measured cells are in the original carrier.
    outside=decode_surface(encode_surface(
        np.array([[2.51+i*.025,.01,.01] for i in range(20)]),GRAPH_VOXEL_M))
    assert len(outside)==20 and not (outside & set(original))
    donor_cells=set(original[:80])|set(outside)
    b=row("f002:front")
    b["attributes"][0]["values"][GRAPH_FIELD]=encode_surface(
        voxel_centers(donor_cells,GRAPH_VOXEL_M),GRAPH_VOXEL_M)
    assert len(cells(b))==100 and len(cells(b)&cells(a))==80
    rows,labels,pairs=setup(a,b)
    pairs["p1"].update(shared_voxels=80,target_voxels=100,reference_voxels=len(original),
                       target_surface_fraction=.8,reference_surface_fraction=80/len(original))
    plans=measured_plan(rows,labels,pairs)
    assert set(plans)=={"b"}
    assert len(plans["b"]["clipped_observation_keys"])==1
    result=merged_rows(rows,plans)
    assert cells(result["a"])==cells(a)
    assert len(result["a"]["attributes"])==2
    assert result["a"]["attributes"][1]["values"]["polygon"]==b["attributes"][0]["values"]["polygon"]
    assert len(cells(b))==100
