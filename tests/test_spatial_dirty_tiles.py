"""Exact incremental versus independent full native computation, no GPU."""
from copy import deepcopy
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.spatial_tiles import SpatialTiles, clearance_raster, frontier_components


def oracle_equal(a,b):
    assert a[2]==b[2]
    assert {k:v for k,v in a[1].items() if k!="coverage_cache_stats"}=={
        k:v for k,v in b[1].items() if k!="coverage_cache_stats"}
    assert [x.dictionary() for x in a[0]]==[x.dictionary() for x in b[0]]
    json.dumps(a[1])
    json.dumps([x.dictionary() for x in a[0]])


def source(free,occupied,origin=(-48,-48),*,conflict=None,walk=None):
    clear=distance_transform_edt(free)*.1-.05
    floor=Floor(0,0.,.1,origin,free.copy(),occupied.copy(),clear,free&(clear>=.1),
                heights=np.zeros(free.shape))
    if conflict is not None:floor.review_conflict=conflict.copy()
    if walk is not None:floor.walk=walk.copy()
    return floor


def test_large_single_layer_local_edit_reuses_edges_approaches_frontiers_and_visibility():
    # 16.0 x 16.0 m, 25 independent internal unobserved patches, a single floor.
    shape=(160,160)
    free=np.zeros(shape,dtype=bool)
    free[3:-3,3:-3]=True
    occupied=np.ones(shape,dtype=bool)
    occupied[3:-3,3:-3]=False
    for x in (16,48,80,112,144):
        for z in (16,48,80,112,144):
            free[x:x+5,z:z+5]=False
    f=source(free,occupied)
    fusion=SimpleNamespace(_coverage_cache={},_finalized_layers={0:f},_dirty_layers=set())
    cfg={"cell_m":.1,"robot_clearance_m":.1}
    start=f.xyz((7,7))
    def run(f,incremental):
        fusion._finalized_layers[0]=f
        return assess([f],start,cfg,fusion=fusion,search_elevation=False,incremental=incremental)
    cold=run(f,True);oracle_equal(cold,run(f,False))
    assert cold[1]["raw_frontier_count"]>=20
    # A local observation changes only one of the interior holes.
    free[16:19,16:21]=True
    f=source(free,occupied)
    t=perf_counter();actual=run(f,True);incremental_s=perf_counter()-t
    t=perf_counter();full=run(f,False);full_s=perf_counter()-t
    oracle_equal(actual,full)
    stats=actual[1]["coverage_cache_stats"]
    for stage in ("edge_tiles","component_tiles","boundary_tiles","approach_tiles",
                  "frontier_tiles","frontier_rows","visibility_goals"):
        assert stats.get(stage+"_hits",0)>0, (stage,stats)
        assert stats.get(stage+"_rebuilds",0)<stats[stage+"_hits"], (stage,stats)
    print("DIRTY_TILE_BENCHMARK "+json.dumps({"incremental_seconds":incremental_s,
          "full_seconds":full_s,"speedup":full_s/max(incremental_s,1e-9),
          "raw_frontiers":actual[1]["raw_frontier_count"],
          "stats":{k:v for k,v in stats.items() if isinstance(v,int)}}))


def test_graph_and_frontier_split_merge_and_raster_origin_growth():
    free=np.zeros((75,75),dtype=bool);occupied=np.ones_like(free)
    free[4:70,4:70]=True;occupied[4:70,4:70]=False
    # Split the connected space and unknown boundary across world tile seams.
    free[38,4:70]=False;occupied[38,4:70]=True
    free[38,32:43]=True;occupied[38,32:43]=False
    free[30:46,20:25]=False
    fusion=SimpleNamespace(_coverage_cache={},_finalized_layers={},_dirty_layers=set())
    cfg={"cell_m":.1,"robot_clearance_m":.1}
    start=source(free,occupied,(-35,-35)).xyz((10,10))
    def check(origin):
        f=source(free,occupied,origin)
        fusion._finalized_layers={0:f}
        a=assess([f],start,cfg,fusion=fusion,search_elevation=False)
        b=assess([f],start,cfg,fusion=fusion,search_elevation=False,incremental=False)
        oracle_equal(a,b)
        return a
    before=check((-35,-35))
    free[38,32:43]=False;occupied[38,32:43]=True
    split=check((-35,-35))
    assert split[1]["active_cells"]<before[1]["active_cells"]
    free[38,32:43]=True;occupied[38,32:43]=False
    merged=check((-35,-35))
    assert merged[1]["active_cells"]==before[1]["active_cells"]
    # Absolute coordinates of the old map stay the same while the array grows.
    free=np.pad(free,((34,4),(3,7)))
    occupied=np.pad(occupied,((34,4),(3,7)))
    expanded=check((-69,-38))
    assert expanded[1]["coverage_cache_stats"].get("edge_tiles_hits",0)>0
    assert expanded[1]["active_cells"]==before[1]["active_cells"]


def test_tiled_frontier_components_random_splits_and_cross_corner_links():
    from scipy.ndimage import label
    rng=np.random.default_rng(201)
    cache=SpatialTiles()
    mask=rng.random((83,91))<.35
    origin=(-35,-38)
    for _ in range(8):
        tiled=frontier_components(mask,origin,cache)
        labels,n=label(mask,structure=np.ones((3,3),dtype=int))
        full=[np.argwhere(labels==i) for i in range(1,n+1)]
        assert [x.tolist() for x in tiled]==[x.tolist() for x in full]
        x,z=rng.integers(0,70,size=2)
        mask[x:x+9,z:z+9]=~mask[x:x+9,z:z+9]


def test_exact_clearance_changes_and_expansion():
    rng=np.random.default_rng(17)
    cache=SpatialTiles()
    free=np.ones((105,125),dtype=bool)
    free[0,:]=free[-1,:]=free[:,0]=free[:,-1]=False
    free[24,35]=free[70,85]=False
    origin=(-65,-71)
    for step in range(8):
        actual=clearance_raster(free,origin,.1,cache)
        expected=distance_transform_edt(free)*.1-.05
        np.testing.assert_array_equal(actual,expected)
        if step==0:
            free[24,35]=True
            free[13,15]=False
        else:
            x,z=rng.integers(5,95,size=2)
            free[x:x+2,z:z+3]=~free[x:x+2,z:z+3]
    assert cache.stats["clearance_tiles_hits"]>0
    free=np.pad(free,((34,3),(6,5)),constant_values=True)
    free[0,:]=free[-1,:]=free[:,0]=free[:,-1]=False
    origin=(-99,-77)
    np.testing.assert_array_equal(clearance_raster(free,origin,.1,cache),
                                  distance_transform_edt(free)*.1-.05)


def test_fusion_local_clearance_matches_full():
    fusion=Fusion(.1,.1,0)
    points=np.array([[x*.1+.05,0,z*.1+.05] for x in range(75) for z in range(75)])
    fusion.observe_points(points,[.5,.6,.5],[.5,0,.5],raycast=False)
    first=fusion.finalize(incremental=True)
    assert first[0].clearance_tile_stats["clearance_tiles_rebuilds"]>1
    fusion.observe_points(np.array([[1.05,.5,1.05]]),[.5,.6,.5],[.5,0,.5],raycast=False)
    local=fusion.finalize(incremental=True)
    assert local[0].clearance_tile_stats["clearance_tiles_hits"]>0
    full=fusion.finalize(incremental=False)
    assert [x.dictionary() for x in local]==[x.dictionary() for x in full]
