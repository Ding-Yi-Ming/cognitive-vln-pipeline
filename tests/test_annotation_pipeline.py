"""Evidence separation, multi-view fusion and atomic GPT deltas (no external calls)."""
from copy import deepcopy
import numpy as np
import pytest

from cognitive_vln.pipeline.world import World
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.annotation import partition_regions
from cognitive_vln.semantic.map import build_automatic_evidence, build_geometry_evidence, route_evidence
from cognitive_vln.semantic.review import validate_review, representative_refs, select_review_views
from cognitive_vln.semantic.navigation import Planner
from cognitive_vln.semantic.task_query import query, matches_target
from cognitive_vln.semantic.retrieval import decision_input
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
    traces=[{'decisions':[{'frame':'f0','choice':{'room':'hallway','room_features':[]}}]}]
    return old,traces


def test_final_thickness_filter_uses_corrected_category_before_binding(tmp_path):
    from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
    old, traces = fixture()
    old["semantic"]["entities"] = {
        eid: {"category": category, "position": [.8, .5, .8], "evidence_refs": ["f0:front"]}
        for eid, category in (("thin", "mirror"), ("keep", "sofa"), ("unchanged", "bed"))}
    auto = build_automatic_evidence(old, tmp_path, traces)
    plane = [[x/40., y/40., .8] for x in range(48) for y in range(20)]
    for row in auto["semantic"]["entities"].values():
        row["detections"] = [{"frame": "f0:front", "values": {
            GRAPH_FIELD: encode_surface(plane, GRAPH_VOXEL_M)}}]
    review = {"region_updates": {}, "new_entities": {}, "entity_updates": {
        eid: {"status": "corrected", "category": category, "evidence_refs": ["f0:front"]}
        for eid, category in (("thin", "sofa"), ("keep", "mirror"))},
        "relations": [{"subject": "thin", "object": "keep", "type": "near"}]}
    result = build_geometry_evidence(auto, review, tmp_path, traces)
    assert set(result["semantic"]["entities"]) == {"keep"}
    excluded = result["semantic_observation_audit"]["excluded_review_entities"]
    assert {eid: r["minimum_m"] for eid, r in excluded.items()} == {"thin": .2, "unchanged": .3}
    assert all(not set(excluded).intersection(row["entities"])
               for table in (result["geometry"]["nodes"], result["semantic"]["regions"])
               for row in table.values())
    assert "visual:0" not in result["semantic"]["relations"]


def test_atomic_region_review_and_dynamic_query(tmp_path):
    old,traces=fixture();auto=build_automatic_evidence(old,tmp_path,traces)
    rid=next(iter(auto['semantic']['regions']))
    review={'scene':'test','region_updates':{rid:{'category':'room','features':['sofa','television'],
                'status':'uncertain','evidence_refs':['f0:front']}},
            'entity_updates':{},'new_entities':{},'relations':[],'revisit_requests':[]}
    assert validate_review(review,auto,traces)==review
    result=build_geometry_evidence(auto,review,tmp_path,traces)
    region=result['semantic']['regions'][rid]
    assert region['label']=='room'
    assert region['category']=='room' and region['features']==['sofa','television']
    assert 'memories' not in result['semantic']
    assert result['geometry']['nodes']['a']['position']==old['geometry']['nodes']['a']['position']
    assert result['geometry']['edges']['a>b']['path']==old['geometry']['edges']['a>b']['path']
    for patch in ({'category':'unknown'}, {'category':'room','features':[]},
                  {'category':'room','features':['behind the door']},
                  {'category':'lounge behind round-inset door'},
                  {'category':'room','label':'verbose name'}):
        bad=deepcopy(review);bad['region_updates'][rid].update(patch)
        with pytest.raises(ValueError):validate_review(bad,auto,traces)
    bad=deepcopy(review);bad['region_updates']={}
    with pytest.raises(ValueError):validate_review(bad,auto,traces)
    bad=deepcopy(review);bad['memory_updates']={}
    with pytest.raises(ValueError):validate_review(bad,auto,traces)
    cfg=read_json('configs/main.json');f=Floor.load(result['floor_maps'][0]);planner=Planner(result,[f],cfg)
    planner.task_queries={'route_targets':[], 'goal_targets':[query({'kind':'region','category':'theater room'})]}
    assert rid in planner.query_anchors()[0]
    edge=result['geometry']['edges']['a>b']
    point=result['geometry']['nodes']['a']['position'];forward=[1,0,0]
    option=planner.candidate(point,forward,'b',edge['path'],['a>b'],['a','b'],'known');option['id']='A'
    payload=decision_input(planner,'a',point,forward,[option],{'movements':[]},'Go to the TV room.','compact','topology')
    assert payload['candidates'][0]['region']==['room']
    assert payload['candidates'][0]['region_features']=={rid:['sofa','television']}
    assert 'semantic_memory' not in payload['environment']
    assert planner.query_anchors()[1]
    # Category takes precedence over distinguishing attributes when known.
    review['region_updates'][rid]={'category':'theatre room','features':['sofa','television'],
                                 'status':'confirmed','evidence_refs':['f1:front']}
    validate_review(review,auto,traces)
    confirmed=build_geometry_evidence(auto,review,tmp_path,traces)
    assert confirmed['semantic']['regions'][rid]['label']=='theater room'


def test_dynamic_path_features_and_direction_are_not_frozen_prose(tmp_path):
    from cognitive_vln.semantic.map import rebuild_semantics
    old,traces=fixture();data=build_automatic_evidence(old,tmp_path,traces)
    r1=next(iter(data['semantic']['regions']));r2='theater'
    r=data['semantic']['regions'][r1]
    r.update(category='living room',label='living room',features=[])
    data['semantic']['regions'][r2]={**deepcopy(r),'category':'theater room','label':'theater room',
                                    'features':['television'],'nodes':['b'],'anchors':['b']}
    r['nodes']=['a'];r['anchors']=['a']
    nodes=data['geometry']['nodes'];nodes['a']['regions']=[r1];nodes['b']['regions']=[r2]
    data['semantic']['entities']['o']={'name':'sofa','category':'sofa','aliases':['couch'],
        'attributes':{'shape':'curved','color':'white'},'region':r2,
        'position':[nodes['b']['position'][0],.2,nodes['b']['position'][2]+.1],
        'targets':[{'node':'b','kind':'near_landmark'}],'views':[{'node':'b','frame':'f1:front'}],
        'evidence_refs':['f1:front'],'threshold':None,'status':'confirmed'}
    target=query({'kind':'object','category':'couch','attributes':{'shape':'curved'}})
    assert matches_target(target,data['semantic']['entities']['o'])
    assert not matches_target(query({'kind':'object','category':'curved'}),data['semantic']['entities']['o'])
    f=Floor.load(data['floor_maps'][0]);rebuild_semantics(data,[f])
    cfg=read_json('configs/main.json');planner=Planner(data,[f],cfg)
    planner.task_queries={'route_targets':[],'goal_targets':[target]}
    def payload(a,b,heading,query):
        edge=data['geometry']['edges'][f'{a}>{b}']
        option=planner.candidate(nodes[a]['position'],heading,b,edge['path'],[f'{a}>{b}'],[a,b],'known')
        option['id']='A'
        return decision_input(planner,a,nodes[a]['position'],heading,[option],{'movements':[]},query,'compact','topology')['candidates'][0]
    before=deepcopy(data)
    forward=payload('a','b',[1,0,0],'Enter the theater room and stop near the curved couch.')
    reverse=payload('b','a',[1,0,0],'Go into the living room.')
    assert any(e['type']=='enter_region' and e['label']=='theater room' for e in forward['events'])
    assert any(e['type']=='enter_region' and e['label']=='living room' for e in reverse['events'])
    assert forward['start_heading']!=reverse['start_heading']
    assert forward['at_destination'][0]['attributes']=={'shape':'curved'}
    assert all('color' not in e.get('attributes',{}) for e in forward['events'])
    assert data==before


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

def test_atomic_region_names_in_map_only_packet(tmp_path):
    from cognitive_vln.semantic.semantic_atoms import region_fields
    from cognitive_vln.semantic.map_only_retrieval import decision_input
    from cognitive_vln.semantic.map_only_policy import query_anchors
    old,traces=fixture();auto=build_automatic_evidence(old,tmp_path,traces)
    rid=next(iter(auto["semantic"]["regions"]))
    for title in ("room with sofa", "mixed functional area", "mixed-use zone",
                  "kitchen and dining room", "luxurious bedroom", "small bathroom"):
        with pytest.raises(ValueError): region_fields(title,[])
    for title in ("home office","walk-in closet","music studio","laundry room"):
        assert region_fields(title,[])["label"]==title
    assert region_fields("room",["sofa","television"])=={
        "category":"room","label":"room","features":["sofa","television"]}
    review={"scene":"test","region_updates":{rid:{"category":"room",
        "features":["sofa","television"],"status":"uncertain","evidence_refs":["f0:front"]}},
        "entity_updates":{},"new_entities":{},"relations":[],"revisit_requests":[]}
    result=build_geometry_evidence(auto,review,tmp_path,traces)
    cfg=read_json("configs/main.json");f=Floor.load(result["floor_maps"][0])
    planner=Planner(result,[f],cfg,policy="map_only")
    point=result["geometry"]["nodes"]["a"]["position"];edge=result["geometry"]["edges"]["a>b"]
    opt=planner.candidate(point,[1,0,0],"b",edge["path"],["a>b"],["a","b"],"known");opt["id"]="A"
    packet=decision_input(planner,"a",point,[1,0,0],[opt],{"movements":[]},
                          "Go to the room with the television.","compact","region_topology")
    assert packet["environment"]["region"]==["room"]
    assert packet["environment"]["region_features"]=={rid:["sofa","television"]}
    assert packet["candidates"][0]["region"]==["room"]
    assert packet["candidates"][0]["region_ids"]==[rid]
    assert rid in query_anchors(planner,"Go to the room with the television.")[0]
    # A generic feature alone is not a fake object approach or a region query.
    assert not query_anchors(planner,"Stand by the television.")[0]
    # Different physical regions may share a single unmodified functional name.
    assert region_fields("bedroom",["four-poster bed"])["label"]==region_fields("bedroom",["blue wallpaper"])["label"]
