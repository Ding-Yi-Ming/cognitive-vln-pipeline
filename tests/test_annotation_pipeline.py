"""Evidence separation, multi-view fusion and GPT deltas (no external calls)."""
from copy import deepcopy
import numpy as np
import pytest

from cognitive_vln.pipeline.world import World
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.annotation import partition_regions
from cognitive_vln.v3.map import build_automatic_evidence, build_geometry_evidence, route_evidence
from cognitive_vln.v3.review import validate_review, representative_refs, select_review_views
from cognitive_vln.v3.navigation import Planner
from cognitive_vln.v3.retrieval import decision_input
from cognitive_vln.io import read_json


def test_multiview_instance_fusion_keeps_adjacent_small_objects_separate():
    world=World('test',{'cell_m':.1,'floor_bin_m':.7},{'radius_m':.1})
    def add(frame,x,confidence):
        return world.entity('tissue box','landmark',frame,[x,1.,0.],'yoloe_rgbd',confidence,
            {'bounds_xyz':[[x-.04,.95,-.04],[x+.04,1.05,.04]],'center_xyz':[x,1.,0.],
             'confidence':confidence,'mask_pixels':60,'depth_supported_pixels':50})
    a=add('f0:front',0.,.65);b=add('f0:front',.22,.8)
    assert a!=b and add('f1:front',.025,.91)==a and add('f1:front',.235,.7)==b
    assert len(world.entities)==2 and np.isclose(world.entities[a]['position'][0],.0125)
    assert world.entities[a]['instance_observations']==2
    row={'evidence_refs':world.entities[a]['evidence_refs'],'detections':world.entities[a]['attributes']}
    assert representative_refs(row,1)==['f1:front']


def test_watershed_covers_every_nav_cell_without_crossing_wall():
    nav=np.zeros((30,20),dtype=bool);nav[:12,:]=True;nav[18:,:]=True;nav[12:18,9:11]=True
    clearance=np.full(nav.shape,.1);clearance[:12,:]=.60;clearance[18:,:]=.60
    f=Floor(0,0,.1,(0,0),nav,~nav,clearance,nav)
    nodes={n:{'position':f.xyz(c),'cell':list(c),'floor':0,'clearance_m':float(clearance[c])} for n,c in [('a',(5,5)),('b',(24,5))]}
    regions=partition_regions([f],nodes)
    assert len(regions)==2 and nodes['a']['regions']!=nodes['b']['regions']
    cells=[tuple(c) for r in regions.values() for c in r['cells']]
    assert len(cells)==len(set(cells))==int(nav.sum())
    assert all(nav[c] for c in cells)
    for r in regions.values():
        pending={tuple(c) for c in r['cells']};stack=[pending.pop()]
        while stack:
            for q,_ in f.neighbors(stack.pop()):
                if q in pending:pending.remove(q);stack.append(q)
        assert not pending


def fixture():
    nav=np.ones((24,24),dtype=bool);f=Floor(0,0.,.1,(0,0),nav,~nav,np.ones_like(nav,dtype=float),nav)
    pos={'a':f.xyz((8,8)),'b':f.xyz((16,8))}
    nodes={n:{'position':p,'floor':0,'cell':list(f.index(p)),'adjacent':[f'{n}>{other}'],'clearance_m':.5,
              'regions':[],'roles':['transit'],'entities':[]} for n,p in pos.items() for other in pos if n!=other}
    edges={f'{n}>{other}':{'from':n,'to':other,'path':[pos[n],pos[other]],'length_m':.8,'clearance_m':.5} for n in nodes for other in nodes if n!=other}
    frames={f'f{i}':{'pose':{'position':p},'views':{'front':{'camera':{'position':[p[0],1.25,p[2]],'rotation_xyzw':[0,0,0,1],
              'cx':8,'cy':8,'fx':8,'fy':8}}}} for i,p in enumerate(pos.values())}
    old={'geometry':{'nodes':nodes,'edges':edges},'semantic':{'entities':{}},'frames':frames,'floor_maps':[f.dictionary()],
         'source':{'scene':'test'},'settings':{'robot_clearance_m':.1}}
    traces=[{'decisions':[{'frame':'f0','choice':{'room':'hallway','memory_cues':{'front':['Striped door with room number 12']}}}]}]
    return old,traces


def test_memory_deltas_anchor_to_observed_views_and_enter_route_and_qwen(tmp_path):
    old,traces=fixture();auto=build_automatic_evidence(old,tmp_path,traces)
    rid=next(iter(auto['semantic']['regions']));mid=next(iter(auto['semantic']['memories']))
    assert auto['semantic']['memories'][mid]['nodes']==['a']
    review={'scene':'test','region_updates':{},'entity_updates':{},'new_entities':{},'relations':[],
            'revisit_requests':[],'memory_updates':{mid:{'text':'Blue striped door with number 12','status':'corrected','evidence_refs':['f0:front']},
                'memory_new':{'text':'A distinctive mirror','status':'confirmed','evidence_refs':['f1:front']}}}
    assert validate_review(review,auto,traces)==review
    result=build_geometry_evidence(auto,review,tmp_path,traces)
    assert result['semantic']['memories'][mid]['nodes']==['a']
    assert result['semantic']['memories']['memory_new']['nodes']==['b']
    assert result['geometry']['nodes']['a']['position']==old['geometry']['nodes']['a']['position']
    assert result['geometry']['edges']['a>b']['path']==old['geometry']['edges']['a>b']['path']
    assert mid in result['geometry']['nodes']['a']['semantic_attributes']['memories']
    edge=result['geometry']['edges']['a>b'];assert 'nearby_entity_ids' in edge
    assert any(e['type']=='semantic_memory' for e in edge['events'])
    # Correction cannot cite arbitrary unseen images or inject coordinates.
    bad=deepcopy(review);bad['memory_updates'][mid]['evidence_refs']=['f1:front']
    with pytest.raises(ValueError):validate_review(bad,auto,traces)
    bad=deepcopy(review);bad['memory_updates'][mid]['position']=[999,0,999]
    with pytest.raises(ValueError):validate_review(bad,auto,traces)
    cfg=read_json('configs/main.json');f=Floor.load(result['floor_maps'][0]);planner=Planner(result,[f],cfg)
    assert 'a' in planner.query_anchors('Go past the striped door.')[1]
    assert 'a' in result['decision_graph']['nodes']
    point=result['geometry']['nodes']['a']['position'];forward=[1,0,0]
    option=planner.candidate(point,forward,'b',edge['path'],['a>b'],['a','b'],'known');option['id']='A'
    payload=decision_input(planner,'a',point,forward,[option],{'movements':[]},'Go past the striped door.','compact','topology')
    assert 'striped door' in payload['environment']['semantic_memory'][0]['description']
    assert any(e['type']=='semantic_memory' for e in payload['candidates'][0]['events'])


def test_route_reads_do_not_clear_portal_connections():
    old,_=fixture();nodes=old['geometry']['nodes'];p=nodes['a']['position']
    old['semantic']['entities']={'door':{'category':'door','name':'door','position':p,'threshold':'a','connections':['r1','r2'],'views':[],'targets':[]}}
    before=deepcopy(old)
    route_evidence(old,old['geometry']['edges']['a>b']['path'],['a','b'])
    assert old==before


def test_review_prefers_high_quality_representative_frame():
    data={'frames':{f'f{i}':{'views':{'front':{}}} for i in range(3)},'semantic':{'regions':{'r':{'evidence_refs':['f0:front','f1:front','f2:front']}},
        'entities':{'e':{'status':'multi_view_detection','evidence_refs':['f0:front','f1:front','f2:front'],'detections':[
            {'frame':f'f{i}:front','values':{'depth_supported_pixels':4,'confidence':conf,'mask_pixels':20}} for i,conf in enumerate([.8,.9,.1])]}}}}
    assert select_review_views(data,max_views=1)==['f1:front']
