from types import SimpleNamespace
from copy import deepcopy

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.semantic import describe_topology, bind
from cognitive_vln.reasoning.annotation import approach_nodes, partition_regions
from cognitive_vln.reasoning.navigation import Planner
from cognitive_vln.reasoning.live_semantics import LiveSemantic
from cognitive_vln.reasoning.task_query import query, matches_target
from cognitive_vln.reasoning.review import select_review_views


def fixture(wall=False):
    cfg=read_json('configs/main.json')
    free=np.ones((30,30),dtype=bool);occupied=~free
    if wall: free[:,13]=False;occupied[:,13]=True
    floor=Floor(0,0.,.1,(0,0),free,occupied,np.ones((30,30)),free)
    positions={'a':[1.55,0,2.05],'b':[1.55,0,1.55]}
    nodes={n:{'position':p,'floor':0,'cell':list(floor.index(p)),'adjacent':[f'{n}>{other}'],
              'regions':['r'],'roles':['transit'],'entities':[],'clearance_m':.5}
           for n,p in positions.items() for other in positions if n!=other}
    edges={f'{n}>{other}':{'from':n,'to':other,'path':[positions[n],positions[other]],'length_m':.5,
                           'clearance_m':.5} for n in nodes for other in nodes if n!=other}
    data={'geometry':{'nodes':nodes,'edges':edges},'semantic':{'entities':{},'regions':{'r':{'label':'bathroom','category':'bathroom','anchors':['a']}},'relations':{}},
          'decision_graph':{'nodes':['a','b'],'edges':{}},'settings':{'robot_clearance_m':.1}}
    return cfg,floor,data


def test_actual_rgbd_adds_missing_small_landmark_without_frozen_mutation(tmp_path):
    cfg,floor,data=fixture();original=deepcopy(data)
    planner=Planner(data,[floor],cfg)
    calls=[]
    class Detector:
        def call(self,request):
            calls.append(request)
            return {'detections':[{'category':'tissue box','confidence':.77,'polygon':[[.43,.43],[.57,.43],[.57,.57],[.43,.57]]}]}
    live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),last_views={'front':{'rgb':np.zeros((24,24,3),dtype=np.uint8),'depth':np.ones((24,24)),
        'camera':{'position':[1.55,1.25,2.05],'rotation_xyzw':[0,0,0,1],'cx':11.5,'cy':11.5,'fx':12,'fy':12}}})
    search=LiveSemantic(planner,cfg,Detector(),tmp_path)
    search.set_queries([query({'kind':'object','category':'tissue box'})])
    assert search.state()['state']=='not_yet_grounded'
    assert search.inspect(live)
    entity=next(iter(search.report()['entities'].values()))
    assert entity['name']=='facial tissue holder' and entity['targets']
    assert np.isclose(entity['position'][2],1.05)
    assert entity['status']=='live_single_view_unconfirmed'
    assert data==original
    assert not search.inspect(live) and len(calls)==1
    assert (tmp_path/'00000_front.png').is_file() and (tmp_path/'00000_front.npz').is_file()


def test_depth_and_wall_prevent_invented_approach(tmp_path):
    for wall,depth in [(False,0),(True,1)]:
        cfg,floor,data=fixture(wall);planner=Planner(data,[floor],cfg)
        class Detector:
            def call(self,request):
                return {'detections':[{'category':'tissue box','confidence':.77,'polygon':[[.4,.4],[.6,.4],[.6,.6],[.4,.6]]}]}
        live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),last_views={'front':{'rgb':np.zeros((24,24,3),dtype=np.uint8),'depth':np.full((24,24),depth,dtype=float),
             'camera':{'position':[1.55,1.25,2.05],'rotation_xyzw':[0,0,0,1],'cx':11.5,'cy':11.5,'fx':12,'fy':12}}})
        search=LiveSemantic(planner,cfg,Detector(),tmp_path/str(wall))
        search.set_queries([query({'kind':'object','category':'tissue box'})])
        assert not search.inspect(live)
        assert search.state()['state']=='not_yet_grounded' and not search.report()['entities']
        assert search.state()['live_visible'][0]['depth_localized']==bool(depth)


def test_target_identity_and_open_semantics():
    target=query({'kind':'object','category':'tissue box'})
    assert not matches_target(target,{'name':'box','category':'box'})
    assert not matches_target(target,{'name':'toilet','category':'toilet'})
    assert matches_target(target,{'name':'white tissue box','category':'tissue box'})
    cfg,floor,data=fixture();nodes=data['geometry']['nodes'];edges=data['geometry']['edges']
    frames={'f':{'pose':{'position':nodes['a']['position']},'views':{'front':{}}}}
    _,entities,_=bind(nodes,edges,frames,[],{'s':{'category':'tissue box','position':None,'views':['f:front'],'confidence':.29,'attributes':[]}},advanced=False)
    assert len(entities)==1 and next(iter(entities.values()))['semantic_status']=='unconfirmed_detection'


def test_four_dimensions_and_selective_review():
    _,floor,data=fixture();nodes=data['geometry']['nodes'];edges=data['geometry']['edges']
    regions=partition_regions([floor],nodes)
    assert len(regions)==1 and all(n['regions'] for n in nodes.values())
    for n in nodes.values():
        describe_topology(n,nodes,[edges[e] for e in n['adjacent']])
        assert 'importance' not in n and 'endpoint' in n['roles']
        assert all(f'{key}_attributes' in n for key in ['geometry','topology','semantic','navigation'])
    isolated={'position':[0,0,0],'roles':[]};describe_topology(isolated,{},[])
    assert 'isolated' in isolated['roles'] and 'endpoint' not in isolated['roles']
    data={'frames':{str(i):{'views':{'front':{}}} for i in range(9)},'semantic':{'entities':{},'regions':{'r':{'evidence_refs':['0:front','1:front','2:front']}}}}
    assert len(select_review_views(data,max_views=1,required_refs=['8:front']))==2


def test_embedding_synonym_detector_retrieval_and_depth(tmp_path):
    from cognitive_vln.reasoning.embedding_search import EmbeddingSearch
    from test_task_query_visual import FakeEncoder
    cfg,floor,data=fixture()
    original=deepcopy(data)
    encoder=EmbeddingSearch(FakeEncoder(),data,["facial tissue holder","toilet"],cfg["embedding"])
    queries,log=encoder.search("Stop beside the paper tissues.")
    assert queries["goal_targets"][0]["category"]=="facial tissue holder"
    assert log["matches"][-1]["source"]=="detector_vocabulary"
    class Detector:
        def call(self,request):
            polygon=[[.43,.43],[.57,.43],[.57,.57],[.43,.57]]
            return {"detections":[{"category":request["classes"][0],"confidence":.77,"polygon":polygon},
                                  {"category":"toilet","confidence":.99,"polygon":polygon}]}
    planner=Planner(data,[floor],cfg)
    live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),
        last_views={"front":{"rgb":np.zeros((24,24,3),dtype=np.uint8),"depth":np.ones((24,24)),
        "camera":{"position":[1.55,1.25,2.05],"rotation_xyzw":[0,0,0,1],
                  "cx":11.5,"cy":11.5,"fx":12,"fy":12}}})
    supplement=LiveSemantic(planner,cfg,Detector(),tmp_path,search=encoder)
    supplement.set_queries(queries["goal_targets"])
    assert supplement.can_scan(live.position)
    assert supplement.inspect(live)
    report=supplement.report()
    assert len(report["entities"])==1
    entity=next(iter(report["entities"].values()))
    assert entity["category"]=="facial tissue holder" and entity["aliases"]==[]
    assert entity["label_match"]=="category" and entity["semantic_similarity"]==1.
    assert entity["status"]=="live_single_view_unconfirmed"
    assert entity["targets"] and entity["attributes"]=={}
    assert report["scans"][0]["label_similarity"]["facial tissue holder"] == {"facial tissue holder": 1.}
    assert not supplement.can_scan(live.position)
    assert data==original


def test_all_instruction_landmarks_seen_despite_existing_goal_and_duplicate(tmp_path):
    cfg,floor,data=fixture()
    # Old tissue box in the exact position of the first mask.
    data["semantic"]["entities"]["known"]={"name":"tissue box","category":"tissue box","aliases":[],
        "region":"r","position":[1.55,1.25,1.05],"views":[],"targets":[{"node":"b","kind":"near_landmark"}],
        "threshold":None,"connections":[],"evidence_refs":[],"status":"confirmed","attributes":{}}
    original=deepcopy(data)
    planner=Planner(data,[floor],cfg)
    calls=[]
    def detection(label,x):
        return {"category":label,"confidence":.8,"polygon":[[x-.04,.46],[x+.04,.46],[x+.04,.54],[x-.04,.54]]}
    class Detector:
        def call(self,request):
            calls.append(request)
            return {"detections":[detection("tissue box",.5),detection("tissue box",.82),
                                  detection("chair",.23),detection("unrelated lamp",.7)]}
    live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),
        last_views={"front":{"rgb":np.zeros((24,24,3),dtype=np.uint8),"depth":np.ones((24,24)),
        "camera":{"position":[1.55,1.25,2.05],"rotation_xyzw":[0,0,0,1],"cx":11.5,"cy":11.5,"fx":12,"fy":12}}})
    supplement=LiveSemantic(planner,cfg,Detector(),tmp_path)
    supplement.set_queries([query({"kind":"object","category":"chair"}),query({"kind":"object","category":"tissue box"})])
    assert supplement.grounded(supplement.queries[1])==["known"]
    assert supplement.inspect(live)
    first=supplement.report()
    assert sorted(e["category"] for e in first["entities"].values())==["chair","facial tissue holder"]
    assert first["scans"][0]["matched"][0]["entity"]=="known"
    assert len(first["scans"][0]["added"])==2
    assert len(calls)==1 and not supplement.inspect(live)
    # Every class is already grounded; the detector nevertheless runs at
    # a new observation view. Repeated physical coordinates
    # are retained by using a new view ID.
    assert not supplement.can_scan(live.position)
    live.last_views["other"]=live.last_views.pop("front")
    assert not supplement.inspect(live)
    assert len(calls)==2
    assert len(supplement.report()["entities"])==2
    assert len(supplement.report()["scans"][1]["matched"])==3
    assert not supplement.report()["scans"][1]["added"]
    assert data==original


def test_new_verified_approach_node_only_if_no_existing_landing(tmp_path):
    cfg,floor,data=fixture()
    # Move the second map seed farther from the detected target; the floor still
    # contains verified traversable cells near the object.
    data["geometry"]["nodes"]["b"]["position"]=[1.55,0,2.65]
    data["geometry"]["nodes"]["b"]["cell"]=list(floor.index([1.55,0,2.65]))
    data["geometry"]["edges"]["a>b"]["path"]=[[1.55,0,2.05],[1.55,0,2.65]]
    data["geometry"]["edges"]["b>a"]["path"]=[[1.55,0,2.65],[1.55,0,2.05]]
    data["geometry"]["edges"]["a>b"]["length_m"]=.6
    data["geometry"]["edges"]["b>a"]["length_m"]=.6
    original=deepcopy(data)
    # A true FREE-cell connected floor, not a navmesh oracle.
    floor.links={tuple(sorted(((x,z),(x+dx,z+dz)))) for x in range(30) for z in range(30)
                 for dx,dz in ((1,0),(0,1),(1,1),(-1,1))
                 if 0<=x+dx<30 and 0<=z+dz<30}
    planner=Planner(data,[floor],cfg)
    live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),
        last_views={"front":{"rgb":np.zeros((24,24,3),dtype=np.uint8),"depth":np.full((24,24),1.6),
        "camera":{"position":[1.55,1.25,2.05],"rotation_xyzw":[0,0,0,1],"cx":11.5,"cy":11.5,"fx":12,"fy":12}}})
    class Detector:
        def call(self,request):
            return {"detections":[{"category":"tissue box","confidence":.8,"polygon":[[.45,.45],[.55,.45],[.55,.55],[.45,.55]]}]}
    supplement=LiveSemantic(planner,cfg,Detector(),tmp_path)
    supplement.set_queries([query({"kind":"object","category":"tissue box"})])
    assert supplement.inspect(live)
    report=supplement.report()
    assert len(report["nodes"])==1 and len(report["edges"])>=2
    node=next(iter(report["nodes"]))
    entity=next(iter(report["entities"].values()))
    assert entity["targets"][0]["node"]==node
    assert planner.targets[node]
    from cognitive_vln.mapping.geometry import graph_distances
    assert node in graph_distances(planner.nodes,planner.edges,"a")[0]
    assert "a" in graph_distances(planner.nodes,planner.edges,node)[0]
    assert floor.contains(floor.index(planner.nodes[node]["position"]))
    assert data==original
    planner.task_queries={"route_targets":[],"goal_targets":supplement.queries}
    _,options,_=planner.options(live.position,np.array([0.,0.,-1.]),live.local,"Stop beside the tissue box.",{"movements":[]},set())
    assert any(o["goal"]==node for o in options)


def test_view_change_triggers_detection_even_when_all_classes_mapped(tmp_path):
    cfg,floor,data=fixture()
    data["semantic"]["entities"]["known"]={"name":"chair","category":"chair","aliases":[],"region":"r",
        "position":[1.55,1.25,1.55],"views":[],"targets":[{"node":"b","kind":"near_landmark"}],
        "threshold":None,"connections":[],"evidence_refs":[],"status":"confirmed","attributes":{}}
    planner=Planner(data,[floor],cfg)
    calls=[]
    class Detector:
        def call(self,request):
            calls.append(request)
            return {"detections":[]}
    camera={"position":[1.55,1.25,2.05],"rotation_xyzw":[0,0,0,1],"cx":11.5,"cy":11.5,"fx":12,"fy":12}
    live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),
        last_views={"front":{"rgb":np.zeros((24,24,3),dtype=np.uint8),"depth":np.ones((24,24)),"camera":camera}})
    supplement=LiveSemantic(planner,cfg,Detector(),tmp_path)
    supplement.set_queries([query({"kind":"object","category":"chair"})])
    assert not supplement.can_scan(live.position)
    assert not supplement.inspect(live) and len(calls)==1
    camera["rotation_xyzw"]=[0,np.sin(np.deg2rad(7.5)),0,np.cos(np.deg2rad(7.5))]
    assert not supplement.inspect(live) and len(calls)==1
    camera["rotation_xyzw"]=[0,np.sin(np.deg2rad(22.5)),0,np.cos(np.deg2rad(22.5))]
    assert not supplement.inspect(live) and len(calls)==2
    # A view outside the verified map may be observed, never turned into a graph node.
    live.position=[1.55,5,2.05]
    camera["position"]=[1.55,6.25,2.05]
    assert not supplement.inspect(live) and len(calls)==3
    assert not supplement.report()["nodes"]
