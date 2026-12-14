"""Embedding retrieval, physical approaches and current RGB evidence."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cognitive_vln.semantic.task_query import query, retrieve, matches_target, target_approaches
from cognitive_vln.semantic.embedding_search import EmbeddingSearch
from cognitive_vln.semantic.visual_evidence import save_current, decision_visual
from cognitive_vln.semantic.navigation import Planner, rank, navigate
from cognitive_vln.semantic.retrieval import history_window, decision_input
from cognitive_vln.semantic.annotation import approach_nodes
from cognitive_vln.semantic.map import bind_approach_pins
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.pipeline.world import Grid
from test_live_semantics import fixture


class FakeEncoder:
    """Deterministic unit vectors; selected synonyms share a direction, unrelated text does not."""
    def __init__(self):
        self.calls=[]
        self.ids={}
    def call(self, request):
        self.calls.append(request)
        vectors=[]
        for text in request["texts"]:
            key={"settee":"sofa","paper tissues":"tissue box","box of tissues":"tissue box","facial tissue holder":"tissue box"}.get(text,text)
            if key not in self.ids:
                self.ids[key]=len(self.ids)
            v=np.zeros(512,dtype=float)
            v[self.ids[key]]=1
            vectors.append(v.tolist())
        return {"vectors":vectors,"input_tokens":len(vectors),"seconds":.01}


def test_embedding_search_index_cached_and_missing_detector_label(tmp_path):
    cfg,floor,data=objects(tmp_path)
    encoder=FakeEncoder()
    search=EmbeddingSearch(encoder,data,["facial tissue holder","toilet","sofa"],cfg["embedding"])
    calls=len(encoder.calls)
    queries,log=search.search("Pass the long couch then stop beside the curved couch.")
    assert queries["goal_targets"][0]["attributes"]=={"shape":"curved"}
    assert queries["route_targets"][0]["attributes"]=={"size":"long"}
    assert log["matches"][-1]["source"]=="map"
    assert len(encoder.calls)>calls
    calls=len(encoder.calls)
    assert search.search("Pass the long couch then stop beside the curved couch.")[0]==queries
    assert len(encoder.calls)==calls
    missing,report=search.search("Enter the bathroom then stop beside the paper tissues.")
    assert missing["goal_targets"][0]["category"]=="facial tissue holder"
    assert report["matches"][-1]["source"]=="detector_vocabulary"
    from cognitive_vln.mapping.object_vocabulary import detector_prompt_candidates
    assert detector_prompt_candidates(missing["goal_targets"][0]["category"],["facial tissue holder","toilet","sofa"])==["facial tissue holder"]
    assert not report["matches"][-1]["exact_text"]
    assert search.search("Turn left and walk forward.")[0]=={"route_targets":[],"goal_targets":[]}
    assert all(set(req)=={"texts"} for req in encoder.calls)
    with pytest.raises(ValueError):
        query({"kind":"object","category":"couch","relation":"past the red door"})


def test_coarse_alias_retrieval_without_adding_prompt_or_inventing_subtype(tmp_path):
    cfg, floor, data = objects(tmp_path)
    search = EmbeddingSearch(FakeEncoder(), data, ["cabinet", "box", "facial tissue holder", "stand"], cfg["embedding"])
    for text, expected in [("Stop beside the bathroom cabinets", "cabinet"),
                           ("Wait near the guitar case", "box"),
                           ("Wait near the mailbox", "mailbox")]:
        queries, receipt = search.search(text)
        assert queries["goal_targets"][0]["category"] == expected
        if expected=="mailbox":
            assert receipt["matches"][-1]["source"]=="language_family_hint"
            from cognitive_vln.mapping.object_vocabulary import detector_prompt_candidates
            assert "box" in detector_prompt_candidates(expected,["box"])
        else:assert receipt["matches"][-1]["coarse_alias"]
    assert search.search("Turn left and stand there.")[0]["goal_targets"] == []
    assert search.search("Stop beside the tissue box.")[0]["goal_targets"][0]["category"] == "facial tissue holder"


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


def test_structured_instance_retrieval_and_current_rgb_rank(tmp_path):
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
    image,panels=decision_visual(current)
    assert image==current
    assert panels==[{"panel":1,"source":"current_rgb"}]
    assert decision_visual(None)==(None,[])
    assert Image.open(image).getpixel((5,5))==(255,0,0)
    assert Image.open(image).size==(20,20)
    assert not (tmp_path/"0000_decision.jpg").exists()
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


@pytest.mark.parametrize("has_match",[True,False])
def test_navigation_qwen_only_ranks_each_decision(monkeypatch,tmp_path,has_match):
    cfg,floor,data=objects(tmp_path)
    # Use real Planner/decision_input and fake simulator capture, no weights or habitat.
    class FakeLive:
        def __init__(self,sim,planner,cfg):
            self.local=Grid(.1,.7,.1)
            self.last_views={'front':{'rgb':np.full((24,24,3),[255,0,0],dtype=np.uint8)}}
        def capture(self,raw): return True
    monkeypatch.setattr('cognitive_vln.semantic.navigation.Live',FakeLive)
    class Sim:
        def reset(self,start,rotation): return {}
        def pose(self): return {'position':data['geometry']['nodes']['a']['position'],'rotation_xyzw':[0,0,0,1]}
        def forward(self): return np.array([0.,0.,-1.])
    calls=[]
    search=EmbeddingSearch(FakeEncoder(),data,[],cfg["embedding"])
    instruction="Approach the curved couch." if has_match else "Turn left."
    class Model:
        def call(self,req):
            calls.append(req)
            stats={'input_tokens':12,'output_tokens':0,'seconds':.1}
            assert "operation" not in req and "ids" in req
            assert Image.open(req['image'])
            rows=json.loads(req['prompt'].split('\nBest letter:')[0])
            assert 'task_progress' not in rows['environment']
            assert rows['instruction']==instruction
            assert set(rows)=={'instruction','environment','history','local_topology','candidates'}
            assert rows['environment']['visual_evidence']==[{'panel':1,'source':'current_rgb'}]
            assert req['image'].endswith('_current.png')
            assert Image.open(req['image']).size==(24,24)
            if has_match:
                assert rows['environment']['task_landmarks'][0]['query']['category']=='sofa'
            action='replan' if len(calls)==1 else 'stop'
            if action=='stop':
                assert rows['history'][-1]['result']=='requested_replan'
                assert rows['history'][-1]['moved_m']==0
            chosen=next(r['id'] for r in rows['candidates'] if r['action']==action)
            return {'scores':{k:1. if k==chosen else 0. for k in req['ids']},**stats}
    task=SimpleNamespace(start=[1.55,0,2.05],rotation=[0,0,0,1],instruction=instruction)
    output=navigate(Sim(),task,data,[floor],cfg,Model(),'compact',live_dir=tmp_path/'live_semantics'/'trial',search=search)
    assert output['terminal']=='stop' and len(calls)==2
    assert output['llm']['calls']==2 and output['llm']['input_tokens']==24
    assert output['llm']['output_tokens']==0
    assert output['semantic_retrieval']['status']=='ok'
    assert bool(output['semantic_retrieval']['matches'])==has_match
    assert len(output['decisions'])==2
    assert all(d['visual_input']==d['rgb_frame_at_decision']==d['scoring']['input']['image'] for d in output['decisions'])
    assert all(d['scoring']['rule']=='raw_logit_argmax' and 'task_state' not in d for d in output['decisions'])
