"""Sensor-grounded hazards must not be mistaken for traversable or unknown space."""
import json
from math import sqrt

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from cognitive_vln.mapping.geometry import Fusion, Floor, geometry
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.teacher_mapping import validate_action
from cognitive_vln.mapping.hazards import apply_marks, detector_marks


MARK={"category":"swimming_pool","view":"front","polygon":[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]}
SETTINGS={"robot_clearance_m":.1}


def camera(x,y=1.25):
    # Optical axis faces straight down: a constant depth returns a real horizontal surface.
    return {"position":[x,y,0.],"rotation_xyzw":[-sqrt(.5),0,0,sqrt(.5)],
            "cx":39.5,"cy":39.5,"fx":40.,"fy":40.}


def observe(fusion,x,ref,depth=None,mark=MARK,y=0):
    layer=fusion.floor(y)["id"]
    fusion.hazards.observe(layer,[x,y,0.],np.full((80,80),1.65) if depth is None else depth,
                           camera(x,y+1.25),ref,mark)


def test_pool_requires_two_independent_stations_and_never_creates_nodes():
    f=Fusion(.1,.1,0.)
    observe(f,0.,"f0:front")
    observe(f,.05,"f1:front")
    f.visit([0.,0.,.05])
    a=f.finalize()[0]
    assert a.suspected_hazard.any() and not a.hazard.any()
    assert not np.any(a.nav&a.suspected_hazard)
    observe(f,.35,"f2:front")
    b=f.finalize()[0]
    assert b.hazard.any()
    assert not b.hazard[b.index([0.,0.,.05])]
    assert not np.any(b.hazard&(b.free|b.occupied|b.nav))
    assert all(len(r["evidence_refs"])>=2 for r in b.hazard_regions if r["status"]=="confirmed_non_traversable")
    loaded=Floor.load(json.loads(json.dumps(b.dictionary())))
    assert np.array_equal(loaded.hazard,b.hazard)
    assert any(r["category"]=="swimming_pool" for r in loaded.hazard_regions)
    layers,audit,_=assess([b],[0.,0.,.05],SETTINGS)
    assert audit["confirmed_non_traversable_cells"]>0
    assert all(not layers[0].hazard[tuple(n["cell"])] for n in geometry(layers)[0].values())


def test_no_depth_or_above_ground_does_not_create_geometry():
    f=Fusion(.1,.1,0.)
    observe(f,0,"f0:front",np.zeros((80,80)))
    observe(f,.35,"f1:front",np.full((80,80),.8))
    f.visit([0.,0.,.05])
    assert not f.finalize()[0].hazard.any()
    assert not f.finalize()[0].suspected_hazard.any()
    assert all(r["status"]=="visual_only_no_depth" for r in f.hazards.report())
    drop={**MARK,"category":"drop_off"}
    observe(f,0,"f2:front",np.full((80,80),1.32),drop)
    assert not f.finalize()[0].suspected_hazard.any()


def test_same_xz_other_height_does_not_confirm_pool():
    f=Fusion(.1,.1,0.)
    observe(f,0,"f0:front")
    observe(f,.35,"f1:front",y=2.88)
    assert len(f.finalize())==2
    assert all(not a.hazard.any() and a.suspected_hazard.any() for a in f.finalize())


def test_only_confirmed_pool_removes_frontier():
    # An observed corridor encloses a broad interior unknown rectangle.
    free=np.zeros((18,18),bool);free[2:16,2:16]=True;free[6:12,6:12]=False
    occupied=np.ones_like(free);occupied[2:16,2:16]=False
    clear=distance_transform_edt(free)*.1-.05
    nav=free&(clear>=.1)
    pool=np.zeros_like(free);pool[6:12,6:12]=True
    unknown=Floor(0,0.,.1,[0,0],free,occupied,clear,nav,suspected_hazard=pool)
    confirmed=Floor(0,0.,.1,[0,0],free,occupied,clear,nav,hazard=pool)
    _,a,_=assess([unknown],[.35,0,.35],SETTINGS)
    layers,b,_=assess([confirmed],[.35,0,.35],SETTINGS)
    assert a["actionable_frontier_groups"]>0
    assert b["actionable_frontier_groups"]==0
    assert b["confirmed_non_traversable_cells"]==36
    nodes,edges=geometry(layers)
    assert nodes and edges and all(not pool[tuple(n["cell"])] for n in nodes.values())


def test_hazard_marks_are_bound_to_actual_view_and_replay(tmp_path):
    req={"phase":"TASK","views":["front"],"max_forward_steps_by_yaw":{"+0":1}}
    choice={"yaw":0,"steps":1,"hazards":[MARK]}
    assert validate_action(choice,req)==choice
    for invalid in ({**MARK,"view":"imaginary"},{**MARK,"category":"unknown_room"},
                    {**MARK,"polygon":[[0,0],[0,0],[0,0]]}):
        with pytest.raises(ValueError):validate_action({**choice,"hazards":[invalid]},req)
    frames={}
    for i,x in enumerate((0.,.35)):
        ident=f"f{i:05}";name=f"{ident}.npy";np.save(tmp_path/name,np.full((80,80),1.65))
        frames[ident]={"id":ident,"episode_id":"task","pose":{"position":[x,0.,0.]},
                       "views":{"front":{"depth":name,"camera":camera(x)}}}
    replay=Fusion(.1,.1,0);live=Fusion(.1,.1,0)
    for ident,frame in frames.items():
        apply_marks(replay,frames,{"frame":ident,"choice":choice},np.load,tmp_path)
        observe(live,frame["pose"]["position"][0],f"{ident}:front")
    assert replay.finalize()[0].dictionary()==live.finalize()[0].dictionary()


def test_water_confidence_threshold_unchanged():
    polygon=MARK["polygon"]
    assert not detector_marks({"detections":[{"category":"water","confidence":.54,"polygon":polygon}]},"front")
    assert detector_marks({"detections":[{"category":"water","confidence":.55,"polygon":polygon}]},"front")


def test_level_water_label_needs_geometric_or_gpt_confirmation():
    f=Fusion(.1,.1,0.)
    depth=np.full((80,80),1.25)
    observe(f,0.,"f0:front",depth)
    observe(f,.35,"f1:front",depth)
    f.visit([0.,0.,.05])
    a=f.finalize()[0]
    assert a.suspected_hazard.any() and not a.hazard.any()
    assert not np.any(a.nav&a.suspected_hazard)
    layer=a.id
    candidates=f.hazards.active_votes(layer,"swimming_pool")
    cell=next(c for c,refs in candidates.items() if len(refs)==2 and c not in f.floor(0.)["walk"])
    f.hazards.confirm_water_review(layer,"swimming_pool",cell,["f0:front"])
    f.invalidate(layer)
    b=f.finalize()[0]
    idx=tuple(np.asarray(cell)-b.origin)
    assert b.hazard[idx]
    f.hazards.rejected.add((layer,"swimming_pool",cell,"f0:front"))
    f.invalidate(layer)
    c=f.finalize()[0]
    idx=tuple(np.asarray(cell)-c.origin)
    assert not c.hazard[idx] and c.suspected_hazard[idx]
