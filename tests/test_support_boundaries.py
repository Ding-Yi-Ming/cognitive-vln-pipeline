"""Geometric dropout boundaries, including actual perspective and sensor baselines."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from cognitive_vln.habitat import camera_points
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.mapping.range_observations import capture_clouds, replay_clouds


def camera(foot, height=.6, pitch=-55., res=128):
    a=np.radians(pitch)/2
    return {"position":(np.asarray(foot)+[0,height,0]).tolist(),
            "rotation_xyzw":[float(np.sin(a)),0,0,float(np.cos(a))],
            "fx":res/2,"fy":res/2,"cx":(res-1)/2,"cy":(res-1)/2}


def plane_depth(cam, *, end_z=-.6, lower=None, res=128):
    """A calibrated depth image, with a real ground edge or a lower plane."""
    u,v=np.meshgrid(np.arange(res),np.arange(res))
    o=np.asarray(cam["position"])
    rays=camera_points(u.ravel(),v.ravel(),np.ones(u.size),cam)-o
    down=rays[:,1]<-.001
    t=np.divide(-o[1],rays[:,1],out=np.zeros(u.size),where=down)
    p=o+rays*t[:,None]
    hole=p[:,2]<end_z
    if lower is not None:
        t[hole&down]=(lower-o[1])/rays[hole&down,1]
        hole[:]=False
    return np.where((t>.1)&(t<5)&~hole,t,0).reshape(u.shape)


def add_view(fusion, foot, **kwargs):
    c=camera(foot)
    fusion.visit(foot)
    fusion.observe(plane_depth(c,**kwargs),c,foot)


def test_visible_contour_marks_boundary_on_first_view_and_repeat_does_not_fake_more_evidence():
    f=Fusion(.1,.1,0,5)
    a,b=[0,0,.1],[.22,0,.1]
    add_view(f,a)
    first=f.finalize()[0]
    # The image contour is a directly observed interface, not a retry count.
    assert all(first.support_boundary[first.index([x,0,-.65])]
               for x in np.arange(-.45,.5,.1))
    assert not f.floors[0]["missing_ground"].confirmed
    for _ in range(4):
        add_view(f,a)
    assert np.array_equal(f.finalize()[0].support_boundary,first.support_boundary)
    assert not f.floors[0]["missing_ground"].confirmed
    add_view(f,b)
    assert f.floors[0]["missing_ground"].confirmed
    layer=f.finalize()[0]
    gap=layer.index([.05,0,-.65]);floor=layer.index([.05,0,-.55])
    assert layer.support_boundary[gap] and layer.blocked[gap]
    assert not layer.occupied[gap] and not layer.free[gap] and not layer.nav[gap]
    assert layer.free[floor] and not layer.blocked[floor]
    # A large visible unsupported patch is blocked inside, not just at its
    # rim. Outside the observed rays/range remains genuinely unknown.
    assert first.contains(first.index([.05,0,-1.4]),first.support_boundary)
    assert layer.contains(layer.index([.05,0,-1.4]),layer.support_boundary)
    assert not layer.contains(layer.index([.05,0,-6.0]),layer.blocked)
    saved=Floor.load(json.loads(json.dumps(layer.dictionary())))
    assert np.array_equal(saved.support_boundary,layer.support_boundary)
    assert np.array_equal(saved.blocked,layer.blocked)
    floors,audit,_=assess([layer],a,{"robot_clearance_m":.1})
    assert audit["support_boundary_cells"]>0
    assert np.array_equal(floors[0].support_boundary,layer.support_boundary)


def test_positive_measured_floor_and_supported_tread_reopen_boundary():
    f=Fusion(.1,.1,0,5)
    add_view(f,[0,0,.1]);add_view(f,[.22,0,.1])
    p=[.05,0,-.65]
    layer=f.finalize()[0]
    assert layer.support_boundary[layer.index(p)]
    # A shallow step is a true support patch, although the original flat
    # plane prediction was wrong and its height differs from the nominal floor.
    tread=np.array([[x*.1+.05,-.15,z*.1+.05] for x in range(-3,4) for z in range(-10,-5)])
    f.observe_points(tread,[0,.6,.1],[0,0,.1],source="ground_depth",raycast=False)
    layer=f.finalize()[0]
    assert not layer.support_boundary[layer.index(p)]
    # Full same-level returns override previously missing support as well.
    add_view(f,[0,0,.1],end_z=-5.)
    layer=f.finalize()[0]
    assert layer.free[layer.index(p)] and not layer.blocked[layer.index(p)]


def test_black_above_floor_and_no_positive_ground_do_not_make_walls():
    f=Fusion(.1,.1,0,5)
    # A horizontal view with no upper-wall/ceiling returns but valid ground.
    for foot in ([0,0,0],[.25,0,0]):
        c=camera(foot,height=1.25,pitch=0.)
        f.visit(foot);f.observe(plane_depth(c,end_z=-10.),c,foot)
    assert not f.finalize()[0].support_boundary.any()
    g=Fusion(.1,.1,0,5)
    for foot in ([0,0,0],[.25,0,0]):
        g.visit(foot);g.observe(np.zeros((128,128)),camera(foot),foot)
    # Without measured ground, repeated darkness alone is not a boundary.
    assert not g.finalize()[0].support_boundary.any()


def test_dropout_contour_requires_real_ground_anchor_and_coherent_patch():
    f=Fusion(.1,.1,0,5)
    c=camera([0,0,0]); f.visit([0,0,0])
    depth=plane_depth(c,end_z=-10.)
    depth[60,60]=0  # isolated invalid pixel on a continuous surface
    f.observe(depth,c,[0,0,0])
    assert not f.finalize()[0].support_boundary.any()
    # A hole in a distant vertical surface is not a ground-edge contour.
    c=camera([0,0,0],height=1.25,pitch=0.)
    d=np.ones((128,128))*.4;d[:,:60]=0
    f=Fusion(.1,.1,0,5);f.visit([0,0,0]);f.observe(d,c,[0,0,0])
    assert not f.floors[0]["missing_ground"].contour
    assert not f.finalize()[0].support_boundary.any()


def test_measured_deep_returns_mark_edge_not_just_far_lower_endpoint():
    f=Fusion(.1,.1,0,5)
    add_view(f,[0,0,.1],lower=-.65)
    add_view(f,[.22,0,.1],lower=-.65)
    layer=f.finalize()[0];ix=layer.index([.05,0,-.65])
    assert layer.blocked[ix] and not layer.nav[ix]
    assert layer.support_boundary.any()


def test_boundary_removes_false_frontier_without_filling_unknown():
    free=np.zeros((20,20),bool);free[3:14,3:14]=True
    occupied=np.zeros_like(free);occupied[2:15,2:15]=True;occupied[free]=False
    occupied[14,5:12]=False
    clearance=distance_transform_edt(free)*.1
    f=Floor(0,0,.1,[0,0],free,occupied,clearance,free.copy())
    start=[.45,0.,.45];cfg={"robot_clearance_m":.1}
    _,a,_=assess([f],start,cfg)
    assert a["actionable_frontier_groups"]>0
    f.support_boundary[14,5:12]=True
    floors,b,_=assess([f],start,cfg)
    assert b["actionable_frontier_groups"]==0 and b["support_boundary_cells"]==7
    assert not floors[0].blocked[15,8] and not floors[0].free[15,8]


def test_ground_depth_packet_keeps_missing_rays_and_replays_exactly(tmp_path):
    f,g=Fusion(.1,.1,0,5),Fusion(.1,.1,0,5)
    for i,foot in enumerate(([0,0,.1],[.22,0,.1])):
        c=camera(foot);depth=plane_depth(c).astype(np.float32)
        v,u=np.nonzero(depth>0);points=camera_points(u,v,depth[v,u],c)
        folder=tmp_path/str(i);folder.mkdir()
        record=capture_clouds(f,[{"source":"ground_depth","origin":c["position"],
            "points":points,"depth":depth,"depth_camera":c}],folder,tmp_path,foot)
        replay_clouds(g,{"pose":{"position":foot},"range_observations":record},tmp_path)
        f.visit(foot);g.visit(foot)
    a,b=f.finalize()[0],g.finalize()[0]
    assert a.support_boundary.any()
    assert a.dictionary()==b.dictionary()


def test_large_ground_hole_is_blocked_inside_in_one_view_and_can_reopen():
    foot=[0,0,.1]; c=camera(foot,height=1.25,pitch=-35.,res=256)
    u,v=np.meshgrid(np.arange(256),np.arange(256))
    o=np.asarray(c["position"])
    rays=camera_points(u.ravel(),v.ravel(),np.ones(u.size),c)-o
    t=np.divide(-o[1],rays[:,1],out=np.zeros(u.size),where=rays[:,1]<-.001)
    xyz=o+rays*t[:,None]
    visible=(t>.10)&(t<5)&(np.linalg.norm(xyz-o,axis=1)<5)
    hole=(np.abs(xyz[:,0])<.50)&(xyz[:,2]<-1.0)&(xyz[:,2]>-2.2)
    clean=np.where(visible,t,0).reshape(u.shape)
    depth=np.where(visible&~hole,t,0).reshape(u.shape)
    f=Fusion(.1,.1,0,5);f.visit(foot);f.observe(depth,c,foot)
    layer=f.finalize()[0]
    assert not f.floors[0]["missing_ground"].confirmed
    # The calibrated 1.0 m x 1.2 m hole has exactly 120 interior grid
    # centres at 0.10 m resolution: every one is directly blocked.
    hole_cells = [layer.index([x*.1+.05,0,z*.1+.05])
                  for x in range(-5,5) for z in range(-22,-10)]
    assert len(hole_cells)==120
    assert all(layer.contains(cell,layer.support_boundary) for cell in hole_cells)
    # The entire accessible path around the observed hole must remain clear.
    for x in (-.75,.75):
        assert layer.contains(layer.index([x,0,-1.65]),layer.free)
        assert not layer.contains(layer.index([x,0,-1.65]),layer.blocked)
    assert not np.any(layer.support_boundary & (layer.occupied|layer.free|layer.walk))
    assert not layer.contains(layer.index([0,0,-6]),layer.blocked)
    # A real return on new observations overrides the direct area everywhere.
    f.observe(clean,c,foot); reopened=f.finalize()[0]
    assert reopened.free[reopened.index([.05,0,-1.65])]
    assert not reopened.blocked[reopened.index([.05,0,-1.65])]


def test_small_depth_dropout_is_not_a_large_region():
    foot=[0,0,.1];c=camera(foot,res=128)
    depth=plane_depth(c,end_z=-10.)
    # Coherent but tiny patch surrounded by valid depth.
    depth[65:70,60:65]=0
    f=Fusion(.1,.1,0,5);f.visit(foot);f.observe(depth,c,foot)
    assert not f.floors[0]["missing_ground"].region
