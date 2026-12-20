"""Regression: useful exploration is distinct from raw height/unknown storage."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from mapping_joint_fixture import global_catalog
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.exploration_goals import build_observation_goals,local_height_patch,useful_unknown_space
from cognitive_vln.mapping.elevation import ElevationEvidence,HEIGHT_QUANTUM_M,MAX_STEP_M,MAX_SLOPE_DEG
from math import tan,radians

def _floor(fid=0,y=0,small=False):
    free=np.zeros((25,25),bool);free[3:12,3:22]=True
    occupied=np.zeros_like(free)
    nav=free.copy()
    if small:
        nav[:]=False;nav[10:12,12]=True
    return Floor(fid,y,.1,(0,0),free,occupied,distance_transform_edt(~occupied)*.1,nav)

def _row(f):
    return {"floor_id":f.id,"frontier_position":f.xyz((11,12)),
        "approach_position":f.xyz((10,12)),"approach_positions":[f.xyz((10,12))],
        "classification":"unconfirmed_open_boundary","boundary_xz_cells":[[11,12]],
        "boundary_cells":1,"local_evidence_signature":"s","expected_gain_cells":1,
        "unknown_interface_cells":[[11,12]],"unknown_target_cells":[[12,12]],
        "conflict_interface_cells":[],"connectivity_review_gain":0,"conflict_resolution_gain":0}

def test_small_cross_linked_band_is_not_an_independent_planar_goal():
    f,g=_floor(),_floor(1,.48,True)
    f.cross_links.add(((10,12),1,(10,12)));g.cross_links.add(((10,12),0,(10,12)))
    assert local_height_patch(g,{0:f,1:g})
    result=build_observation_goals([_row(f),_row(g)],[f,g],{})
    assert [row["floor_id"] for row in result["dispatch_frontiers"]]==[0]
    assert result["suppression_audit"][0]["admission_reason"]=="local_height_patch_not_storey"
    assert g.nav.sum()==2 and g.cross_links

def test_narrow_real_entrance_retained_but_tiny_dead_end_not_dispatched():
    f=_floor();r=_row(f)
    assert build_observation_goals([r],[f],{})["dispatch_frontiers"]
    # Enclose the one unknown cell with positive obstacles.
    f.occupied[12,11]=f.occupied[12,13]=f.occupied[13,12]=True
    result=build_observation_goals([r],[f],{})
    assert not result["dispatch_frontiers"]
    assert result["suppression_audit"][0]["admission_reason"]=="insufficient_potential_space"

def test_unconfirmed_elevation_not_a_global_exploration_target():
    f=_floor();r={**_row(f),"classification":"elevation_passage","elevation_direction":"up",
        "continuation_supported":False,"unknown_interface_cells":[],"unknown_target_cells":[]}
    assert not build_observation_goals([r],[f],{})["dispatch_frontiers"]
    assert build_observation_goals([{**r,"continuation_supported":True}],[f],{})["dispatch_frontiers"]
    request={"phase":"POST_TASK","exploration_scope":"global_completion",
        "global_geometry_ready":False,"no_navigation_exploration_goals":True}
    assert set(global_catalog(request))=={("BLOCKED",None),("UPDATE_MAP",None),("FINISH_PARTIAL",None)}

def _original_supports(ev,p,reference):
    x,z=ev.key(p)
    result=[]
    for h in ev.columns.get((x,z),()):
        y=float(h*HEIGHT_QUANTUM_M)
        if abs(y-reference)>MAX_STEP_M+HEIGHT_QUANTUM_M/2+1e-8 or ev.obstructed(p,y):continue
        def near(key):
            return any(abs(k-h)*HEIGHT_QUANTUM_M<=ev.cell*tan(radians(MAX_SLOPE_DEG))+.025
                for k in ev.columns.get(key,()))
        if (near((x-1,z)) or near((x+1,z))) and (near((x,z-1)) or near((x,z+1))):
            result.append(y)
    return sorted(result,key=lambda y:(abs(y-reference),-y))

def test_supported_surface_cache_matches_original_and_invalidates():
    ev=ElevationEvidence(.1,.1,.5)
    rng=np.random.default_rng(42)
    for x in range(5):
        for z in range(5):
            ev.columns[(x,z)]=set(rng.choice(40,12,replace=False))
    def verify():
        for x in range(5):
            for z in range(5):
                p=[(x+.5)*.1,0,(z+.5)*.1]
                for h in range(0,40,2):
                    assert ev.supports(p,h*.025)==_original_supports(ev,p,h*.025)
    verify();ev.columns[(2,2)].add(50);ev.columns[(2,1)].clear();verify()
    ev.columns={(0,0):{0},(0,1):{0},(1,0):{0}}
    verify()

def test_remote_sweep_cache_reuses_exact_dependencies_and_rechecks_veto():
    from cognitive_vln.mapping.elevation import SweptStepCache
    ev=ElevationEvidence(.1,.1,.5)
    for x in range(-8,9):
        for z in range(-8,9):
            ev.columns[(x,z)]={0 if x<2 else 6}
    a,b=[.05,0,.05],[.30,0,.05]
    veto=set()
    def blocked(p):return ev.key(p) in veto
    cache=SweptStepCache(8)
    def check():
        cold=ev.step(a,b,blocked)
        warm=cache.step(ev,0,a,b,blocked)
        assert (cold is None)==(warm is None)
        if cold is not None:np.testing.assert_array_equal(cold,warm)
        return warm
    assert check() is not None
    assert cache.misses==1
    check();assert cache.hits==1
    ev.columns[(80,80)]={8}
    check();assert cache.hits==2
    veto.add(ev.key(b))
    assert check() is None
    assert cache.misses==2
    check();assert cache.hits==3
    veto.clear();assert check() is not None
    ev.columns[ev.key(b)].add(20)
    assert check() is None
    assert cache.misses==4

def test_actual_raster_exit_can_preserve_narrow_door():
    f=_floor()
    free=f.free;free[:]=False;free[1:12,3:22]=True
    f.nav=free.copy()
    f.occupied[:]=True;f.occupied[free]=False
    f.occupied[0,10:14]=False
    row={**_row(f),"frontier_position":f.xyz((1,11)),"approach_position":f.xyz((2,11)),
        "approach_positions":[f.xyz((2,11))],"boundary_xz_cells":[[1,z] for z in range(10,14)],
        "unknown_interface_cells":[[1,z] for z in range(10,14)],
        "unknown_target_cells":[[0,z] for z in range(10,14)]}
    audit=build_observation_goals([row],[f],{})
    assert audit["dispatch_frontiers"]
    assert audit["dispatch_frontiers"][0]["admission_evidence"]["open_raster_exit"]
