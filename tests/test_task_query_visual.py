"""One-time structured task queries, physical approaches and instance RGB receipts."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cognitive_vln.v3.task_query import query, parse_instruction, retrieve, matches_target, target_approaches
from cognitive_vln.v3.visual_evidence import save_current, decision_visual
from cognitive_vln.v3.navigation import Planner, rank, navigate
from cognitive_vln.v3.retrieval import history_window, decision_input
from cognitive_vln.v3.annotation import approach_nodes
from cognitive_vln.v3.map import bind_approach_pins
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.pipeline.world import Grid
from test_live_semantics import fixture


def test_one_time_query_is_text_only_and_invalid_is_explicit():
    target={'kind':'object','category':'couch','attributes':{'shape':'curved'}}
    doorway={'kind':'object','category':'door'}
    requests=[]
    class Model:
        def call(self, request):
            requests.append(request)
            return {'text':json.dumps({'route_targets':[doorway,target], 'goal_targets':[target]})}
    instruction='Enter the doorway then approach the curved sofa.'
    queries,log=parse_instruction(Model(),instruction)
    assert len(requests)==1 and requests[0]['operation']=='task_query'
    assert 'image' not in requests[0]
    assert set(json.loads(requests[0]['prompt']))=={'instruction','query_example'}
    assert log['status']=='ok' and queries['goal_targets'][0]['category']=='sofa'
    assert [q['category'] for q in queries['route_targets']]==['door']
    assert set(queries)=={'route_targets','goal_targets'}
    class Malformed:
        def call(self,request): return {'text':'not JSON'}
    fallback,report=parse_instruction(Malformed(),instruction)
    assert report['status']=='invalid' and fallback=={'route_targets':[],'goal_targets':[]}
    class OldState:
        def call(self,request): return {'text':json.dumps({'completed':'door','current':'find sofa',
            'route_targets':[],'goal_targets':[target]})}
    assert parse_instruction(OldState(),instruction)[1]['status']=='invalid'
    with pytest.raises(ValueError):
        query({'kind':'object','category':'couch','relation':'past the red door'})


def test_history_window_retains_early_facts_and_recent_order():
    movements=[{'moved_m':i+.1,'events':[{'type':'turn','label':'left'}], 'regions':[],
                'nodes':[], 'result':'arrived','target':str(i)} for i in range(30)]
    # Zero-motion replans are not represented as completed earlier travel.
    movements[3]={'moved_m':0,'events':[],'regions':[],'nodes':[],'result':'requested_replan','target':'REPLAN'}
    samples=history_window(movements,4,4)
    assert len(samples)==8 and samples[0]==(0,movements[0],True)
    assert [i for i,_,_ in samples[-4:]]==[26,27,28,29]
    assert all(row is movements[i] for i,row,_ in samples)
    assert all(x[0]<y[0] for x,y in zip(samples,samples[1:]))
    assert not any(i==3 for i,_,_ in samples)


def objects(tmp_path):
    cfg,floor,data=fixture()
    data['capture_root']=str(tmp_path)
    data['frames']={}
    for eid,attrs,node,color in [('straight',{'shape':'straight','size':'long'},'a','blue'),
                                 ('curved',{'shape':'curved'},'b','green')]:
        ref=f'{eid}:front'
        filename=f'{eid}.png'
        Image.new('RGB',(36,36),color).save(tmp_path/filename)
        data['frames'][eid]={'views':{'front':{'rgb':filename}}}
        data['semantic']['entities'][eid]={'name':'sofa','category':'sofa','aliases':['couch'],
            'attributes':attrs,'position':data['geometry']['nodes'][node]['position'],'region':'r',
            'views':[],'threshold':None,'connections':[],'status':'confirmed',
            'targets':[{'node':node,'kind':'near_landmark'}],'evidence_refs':[ref],
            'visual_pins':[[ref,.5,.5]]}
    return cfg,floor,data


def test_structured_instance_retrieval_and_actual_panel_rank(tmp_path):
    cfg,floor,data=objects(tmp_path);planner=Planner(data,[floor],cfg)
    target=query({'kind':'object','category':'couch','attributes':{'shape':'arched'}})
    state={'route_targets':[],'goal_targets':[target]}
    planner.task_queries=state
    assert matches_target(target,planner.entities['curved'],planner.regions)
    assert not matches_target(target,planner.entities['straight'],planner.regions)
    results=retrieve(planner,[target])[0]['matches']
    assert [(r['entity'],r['match']) for r in results]==[('curved','attribute_and_region_match'),('straight','category_only')]
    assert results[1]['attributes']=={'shape':'straight','size':'long'}
    assert planner.query_anchors()[1]=={'b'}
    options=[{'id':'A','destination':{'targets':[{'entity':'straight'}]},'evidence':[]},
             {'id':'B','destination':{'targets':[{'entity':'curved'}]},'evidence':[]}]
    live=SimpleNamespace(last_views={'front':{'rgb':np.full((20,20,3),[255,0,0],dtype=np.uint8)}})
    current=save_current(live,tmp_path,0)
    image,panels=decision_visual(planner,options,state,current,tmp_path,0)
    assert panels[0]['source']=='current_rgb'
    assert {p['entity']:p['candidate_ids'] for p in panels[1:]}=={'straight':['A'],'curved':['B']}
    assert all(p['marked'] and p['source']=='archived_map_observation' for p in panels[1:])
    assert Image.open(current).getpixel((5,5))==(255,0,0)
    assert Image.open(image).size==(512,584)
    class Model:
        def call(self,req):
            assert req['image']==image
            assert req['ids']==['A','B']
            return {'scores':{'A':-1.,'B':0.}}
    assert rank(Model(),{'visual_evidence':panels},options,image)[0]=='B'


def test_precise_approach_requires_connected_observed_floor():
    _,floor,data=fixture()
    nodes=data['geometry']['nodes'];edges=data['geometry']['edges']
    position=[1.55,0.,1.8]
    row={'position':position,'targets':[]}
    class Observer:
        def __init__(self): self.nodes=nodes
        def floor_anchor(self,mark,maximum):
            return 'a' if isinstance(mark,str) else 'b' if mark[1]==.5 else None
    patch={'approach_pins':[{'kind':'foot_of_bed','pin':['f:front',.5,.8]},
                            {'kind':'front','pin':['f:front',.2,.2]}]}
    bind_approach_pins(row,patch,Observer(),edges)
    assert len(row['targets'])==1 and row['targets'][0]['node']=='b'
    assert row['targets'][0]['evidence_ref']=='f:front'
    assert row['targets'][0]['object_range_m']==.25
    q=query({'kind':'object','category':'bed','relation':'foot_of_bed'})
    assert target_approaches(q,row,strict_relation=True)==row['targets']
    assert not target_approaches(query({'kind':'object','category':'bed','relation':'behind'}),row,strict_relation=True)
    row['targets']=[]
    for node in nodes.values(): node["adjacent"]=[]
    bind_approach_pins(row,patch,Observer(),{})
    assert row['targets']==[]


def test_multiple_geometric_sides_are_not_semantic_orientation():
    nav=np.ones((40,40),dtype=bool)
    floor=Floor(0,0.,.1,(0,0),nav,~nav,np.ones_like(nav,dtype=float),nav)
    center=[2.05,0.,2.05]
    nodes={str(i):{'position':[2.05+dx,0.,2.05+dz],'floor':0,'adjacent':[],
                   'clearance_m':.5} for i,(dx,dz) in enumerate([(0,.6),(.6,0),(0,-.6),(-.6,0)])}
    for i,node in nodes.items():
        node['adjacent']=[f'{i}>{j}' for j in nodes if j!=i]
    assert set(approach_nodes(nodes,[floor],center,['0']))==set(nodes)


@pytest.mark.parametrize("valid_query",[True,False])
def test_navigation_parses_once_and_ranks_each_decision(monkeypatch,tmp_path,valid_query):
    cfg,floor,data=objects(tmp_path)
    # Use real Planner/decision_input and fake simulator capture, no weights or habitat.
    class FakeLive:
        def __init__(self,sim,planner,cfg):
            self.local=Grid(.1,.7,.1)
            self.last_views={'front':{'rgb':np.full((24,24,3),[255,0,0],dtype=np.uint8)}}
        def capture(self,raw): return True
    monkeypatch.setattr('cognitive_vln.v3.navigation.Live',FakeLive)
    class Sim:
        def reset(self,start,rotation): return {}
        def pose(self): return {'position':data['geometry']['nodes']['a']['position'],'rotation_xyzw':[0,0,0,1]}
        def forward(self): return np.array([0.,0.,-1.])
    calls=[]
    target={'kind':'object','category':'sofa','attributes':{'shape':'curved'}}
    class Model:
        def call(self,req):
            calls.append(req)
            stats={'input_tokens':12,'output_tokens':0,'seconds':.1}
            if req.get('operation')=='task_query':
                assert 'image' not in req
                return {'text':json.dumps({'route_targets':[], 'goal_targets':[target]}) if valid_query else 'malformed',**stats}
            assert Image.open(req['image'])
            rows=json.loads(req['prompt'].split('\nBest letter:')[0])
            assert 'task_progress' not in rows['environment']
            assert rows['instruction']=='Approach the curved couch.'
            assert set(rows)=={'instruction','environment','history','local_topology','candidates'}
            assert any(p['source']=='current_rgb' for p in rows['environment']['visual_evidence'])
            if valid_query:
                assert rows['environment']['task_landmarks'][0]['query']['category']=='sofa'
            action='replan' if len(calls)==2 else 'stop'
            if action=='stop':
                assert rows['history'][-1]['result']=='requested_replan'
                assert rows['history'][-1]['moved_m']==0
            chosen=next(r['id'] for r in rows['candidates'] if r['action']==action)
            return {'scores':{k:1. if k==chosen else 0. for k in req['ids']},**stats}
    task=SimpleNamespace(start=[1.55,0,2.05],rotation=[0,0,0,1],instruction='Approach the curved couch.')
    output=navigate(Sim(),task,data,[floor],cfg,Model(),'compact',live_dir=tmp_path/'live_semantics'/'trial')
    assert output['terminal']=='stop' and len(calls)==3
    assert sum(c.get('operation')=='task_query' for c in calls)==1
    assert output['llm']['calls']==3 and output['llm']['input_tokens']==36
    assert output['task_query_call']['status']==('ok' if valid_query else 'invalid')
    assert len(output['decisions'])==2
    assert all(d['scoring']['rule']=='raw_logit_argmax' and 'task_state' not in d for d in output['decisions'])
