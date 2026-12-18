import json
import pytest
torch = pytest.importorskip("torch")
from cognitive_vln.ip_hme import IPHME,tensorize,collate_maps
from cognitive_vln.ip_hme.model import MODES
from cognitive_vln.ip_hme.query import prepare_query,trace,distances
from cognitive_vln.ip_hme.cache import cached_encode
from cognitive_vln.ip_hme.losses import retrieval_loss,graph_loss,alignment_loss,distillation_loss,navigation_loss
from cognitive_vln.ip_hme.dataset import load_manifest,generate_samples
from cognitive_vln.ip_hme.train import step

@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1); torch.manual_seed(173)

@pytest.fixture
def data():
    nodes={'a':{'position':[0,0,0],'floor':0,'regions':['r1'],'clearance_m':.4},
           'b':{'position':[2,0,0],'floor':0,'regions':['r2']},
           'c':{'position':[3,0,0],'floor':0,'regions':['r2']},
           'isolated':{'position':[0,0,.25],'floor':0,'regions':['r3']}}
    def edge(a,b,status='geometry_verified'): return {'from':a,'to':b,'status':status,'length_m':2.}
    return {'schema_version':7,'source':{'scene':'mp3d/s/s.glb','freeze_status':'complete'},
      'geometry':{'nodes':nodes,'edges':{'ab':edge('a','b'),'bc':edge('b','c'),'ai':edge('a','isolated','candidate')}},
      'semantic':{'regions':{'r1':{'label':'living room','status':'confirmed','nodes':['a']},'r2':{'label':'bedroom','status':'confirmed','nodes':['b','c']},'r3':{'label':'bathroom','status':'confirmed','nodes':['isolated']}},
        'entities':{'chair':{'name':'chair','category':'chair','region':'r2','position':[2,0,0],'status':'confirmed','targets':[{'node':'b','visibility_method':'not_verified','requires_visual_confirmation':True}],'views':[{'node':'b','evidence_ref':'frame:01'}]},'bad':{'status':'rejected'}},
        'portals':{'p':{'connections':['r1','r2'],'anchors':['a','b'],'binding_status':'verified_crossing'}},
        'relations':{'fake':{'subject':'r1','object':'r3','type':'connected_passage','status':'uncertain'}}}}


def inputs(graph):
    batch=collate_maps([graph]); q=prepare_query(graph,'go to the chair',[0,0,0],0.)
    batch.update({k:v[None] for k,v in q.items() if isinstance(v,torch.Tensor)})
    batch.update(instruction_tokens=torch.randn(1,8,384),instruction_mask=torch.zeros(1,8,dtype=torch.bool))
    return batch


def test_schema_and_topology(data):
    g=tensorize(data); a=g.lookup['geometry','a']; other=g.lookup['geometry','isolated']; assert other not in distances(g,a)
    assert ('object','bad') not in g.lookup
    assert ('view','chair:0') not in g.lookup
    assert ('approach','chair:0') in g.lookup
    assert g.audit['unverified_geometry_edges']==1
    assert g.features.shape==(len(g.records),32); assert g.features[g.lookup['geometry','b'],19]==0
    q=prepare_query(g,'chair',[0,0,0],0.,local_radius=1.)
    assert not q['local_node_mask'][other]; assert q['task_node_mask'][g.lookup['object','chair']]
    assert q['position_features'].shape==(16,)


@pytest.mark.parametrize('mode',MODES)
def test_budget_gradient_trace(data,mode):
    g=tensorize(data); x=inputs(g); m=IPHME(mode=mode,dropout=0)
    out=m(**x); assert out['map_tokens'].shape==(1,48,256); assert torch.isfinite(out['map_tokens']).all()
    assert abs(float(out['node_importance'].detach().sum())-1)<1e-5
    (out['map_tokens'][0,0,0]+out['retrieval_logits'][0,0]).backward()
    assert m.node_proj[0].weight.grad.abs().sum()>0
    assert trace(g,out,k=3)[0]['id'] in [r['id'] for r in g.records]
    assert ('global_tokens' not in out)==(mode=='joint-no-global')
    assert ('local_tokens' not in out)==(mode=='joint-no-local')


@pytest.mark.parametrize('mode,ignore_i,ignore_p',[('static',True,True),('instruction',False,True),('position',True,False),('joint',False,False)])
def test_condition_isolation(data,mode,ignore_i,ignore_p):
    x=inputs(tensorize(data)); m=IPHME(mode=mode,dim=32,dropout=0).eval()
    with torch.no_grad():
        a=m(**x)['map_tokens']; y=dict(x); y['instruction_tokens']=x['instruction_tokens']+3*torch.randn_like(x['instruction_tokens']); y['task_node_mask']=~x['task_node_mask']
        b=m(**y)['map_tokens']; z=dict(x); z['position_features']=x['position_features']+3; z['local_node_mask']=~x['local_node_mask']; c=m(**z)['map_tokens']
    assert torch.allclose(a,b)==ignore_i; assert torch.allclose(a,c)==ignore_p


def test_batch_padding_cross_map(data):
    g=tensorize(data); batch=collate_maps([g,g]); m=IPHME(dim=32)
    batch['edge_index']=torch.cat([batch['edge_index'],torch.tensor([[0],[len(g.records)]])],1); batch['edge_type']=torch.cat([batch['edge_type'],torch.tensor([0])])
    with pytest.raises(ValueError,match='cross-map'): m.encode_static(**batch)
    x=inputs(g); x['task_node_mask'].zero_(); out=m(**x); assert out['task_fallback'].item()
    x['node_mask'].fill_(True)
    with pytest.raises(ValueError,match='at least one'): m(**x)


def test_cache_invalidation(tmp_path,data):
    p=tmp_path/'map.json'; p.write_text(json.dumps(data)); g=tensorize(data); batch=collate_maps([g]); m=IPHME(dim=32).eval()
    a,hit,path=cached_encode(tmp_path/'cache',p,m,batch); assert not hit
    b,hit,path2=cached_encode(tmp_path/'cache',p,m,batch); assert hit and path==path2 and torch.equal(a,b)
    with torch.no_grad(): m.graph_layers[0].q.weight.add_(.1)
    _,hit,path3=cached_encode(tmp_path/'cache',p,m,batch); assert not hit and path3!=path
    p.write_text(json.dumps(data,indent=2)); _,hit,path4=cached_encode(tmp_path/'cache',p,m,batch); assert not hit and path4!=path3
    m.train()
    with pytest.raises(ValueError,match='eval only'): cached_encode(tmp_path/'cache',p,m,batch)


def test_known_only_losses():
    logits=torch.tensor([[1.,2.,100.,-float('inf')]],requires_grad=True)
    p=torch.tensor([[True,False,False,False]]); k=torch.tensor([[True,True,False,False]])
    loss=retrieval_loss(logits,p,k); loss.backward(); assert logits.grad[0,2]==0
    assert torch.isfinite(retrieval_loss(logits,p&False,k))
    assert torch.isfinite(distillation_loss(logits,torch.tensor([[.5,.5,0.,0.]]),k))
    assert alignment_loss(torch.randn(2,5),torch.randn(2,5),torch.tensor([True,False]))==0
    assert torch.isfinite(navigation_loss(logits,torch.tensor([-1])))


def test_data_split_and_sample(tmp_path,data):
    p=tmp_path/'map.json'; p.write_text(json.dumps(data)); manifest=tmp_path/'manifest.json'
    row={'scene':'s','map':'map.json'}; manifest.write_text(json.dumps({'train':[row],'val':[row]}))
    with pytest.raises(ValueError,match='reused'): load_manifest(manifest)
    manifest.write_text(json.dumps({'train':[row]})); b=load_manifest(manifest)
    ann=tmp_path/'train.json'; ref=tmp_path/'ref.json'
    ann.write_text(json.dumps({'episodes':[{'episode_id':1,'scene_id':'mp3d/s/s.glb','start_position':[0,0,0],'start_rotation':[0,0,0,1],'instruction':{'instruction_text':'go to chair'}}]}))
    ref.write_text(json.dumps({'1':{'locations':[[0,0,0],[2,0,0],[3,0,0]]}}))
    rows,audit=generate_samples(b['train'],ann,ref,stride=1)
    assert len(rows)==2 and audit['samples']==2
    assert [(r['offset'],r['position']) for r in rows]==[(0,[0,0,0]),(1,[2,0,0])]
    assert rows[0]['positive'] and rows[0]['known']-rows[0]['positive']
    assert rows[0]['graph'].lookup['object','chair'] not in rows[0]['known']
    # A deterministic fake backbone is a test double, not pretrained or trained MiniLM.
    class Stub(torch.nn.Module):
        def forward(self,texts):
            z=torch.randn(len(texts),4,384); return z,torch.zeros(len(texts),4,dtype=torch.bool)
        def node_embeddings(self,texts): return self(texts)[0].mean(1)
    model=IPHME(dim=32); loss,metrics=step(model,Stub(),rows[:2],torch.device('cpu'))
    assert torch.isfinite(loss); loss.backward(); assert model.retrieval_query.weight.grad is not None
    assert metrics['labelled_samples']==2


def test_traceable_cached_inference(tmp_path,data):
    from cognitive_vln.ip_hme.infer import infer
    p=tmp_path/'map.json'; p.write_text(json.dumps(data))
    class Stub(torch.nn.Module):
        def forward(self,texts):
            z=torch.arange(384,dtype=torch.float32).expand(len(texts),3,384)/384
            return z,torch.zeros(len(texts),3,dtype=torch.bool)
        def node_embeddings(self,texts): return self(texts)[0].mean(1)
    model=IPHME(dim=32,dropout=0).eval(); backbone=Stub().eval()
    args=(model,backbone,p,tmp_path/'cache','synthetic-test-backbone','go to chair',[0,0,0],0.,torch.device('cpu'))
    a,info=infer(*args); b,again=infer(*args)
    assert not info['cache_hit'] and again['cache_hit'] and torch.equal(a,b)
    assert info['map_tokens_shape']==[1,48,32] and info['node_trace']


def test_padding_and_budget(data):
    from copy import deepcopy
    small=deepcopy(data); small['semantic']['entities']={}; small['semantic']['portals']={}
    g1,g2=tensorize(data),tensorize(small); batch=collate_maps([g1,g2]); m=IPHME(dim=32,dropout=0).eval()
    mem=m.encode_static(**batch); assert not mem[1,len(g2.records):].any()
    # Encoding another map in the same batch must not alter the first map.
    assert torch.allclose(mem[0,:len(g1.records)],m.encode_static(**collate_maps([g1]))[0],atol=2e-6)
    for total in [32,64,96,128]:
        model=IPHME(dim=32,global_queries=total//4,task_queries=total//4,local_queries=total//2,dropout=0).eval()
        with torch.no_grad(): out=model(**inputs(g1))
        assert out['map_tokens'].shape==(1,total,32)


def test_session_reuses_static_memory(tmp_path,data):
    from cognitive_vln.ip_hme.infer import MapSession
    p=tmp_path/'map.json'; p.write_text(json.dumps(data))
    class Stub(torch.nn.Module):
        calls=0
        def forward(self,texts): return torch.ones(len(texts),3,384),torch.zeros(len(texts),3,dtype=torch.bool)
        def node_embeddings(self,texts):
            self.calls+=1; return self(texts)[0].mean(1)
    model=IPHME(dim=32,dropout=0).eval(); backbone=Stub().eval()
    session=MapSession(model,backbone,p,tmp_path/'cache','test',torch.device('cpu'))
    calls=backbone.calls
    session.query('chair',[0,0,0],0.); session.query('bedroom',[2,0,0],1.)
    assert backbone.calls==calls


def test_pose_perturbation_deterministic(data):
    from cognitive_vln.ip_hme.train import perturb_samples
    graph=tensorize(data); r={'graph':graph,'scene':'s','episode_id':'1','offset':0,'position':[0,0,0],
        'heading':0.,'instruction':'chair','query':prepare_query(graph,'chair',[0,0,0],0.),'positive':{0},'known':{0,1}}
    a,u=perturb_samples([r],.25,15,173); b,v=perturb_samples([r],.25,15,173)
    assert u==v==0 and a[0]['position']==b[0]['position'] and a[0]['positive']==r['positive']
    assert a[0]['position']!=r['position'] and a[0]['query']['position_features'].shape==(16,)


def test_route_index_and_shortest_cost(data):
    from cognitive_vln.ip_hme.dataset import _RouteIndex
    from cognitive_vln.ip_hme.query import snap, pose_features
    g = tensorize(data)
    a,b,c = [g.lookup['geometry',name] for name in ('a','b','c')]
    g.adjacency[a].append((c,9.))
    assert distances(g,a,target=c) == {c:4.}
    assert distances(g,c,target=a) == {}
    index = _RouteIndex(g)
    route = [[1.,0.,0.], [2.5,0.,0.], [4.001,0.,0.]]
    matches = index.snap_route(route)
    assert matches[:2] == [snap(g,p) for p in route[:2]] == [(a,1.),(b,.5)]
    assert matches[2][0] is None
    q = pose_features(g,route[0],.3,index=index,snapped=matches[0],local_budget=1)
    assert q['local_node_mask'].sum() == 1 and q['local_node_mask'][a]
    assert q['relative_node_features'][c,5] == pytest.approx(torch.tanh(torch.tensor(.2)).item())
    assert not q['relative_node_features'][g.lookup['geometry','isolated'],6]


def test_checkpointed_attention_matches_full_heads_and_dropout(monkeypatch):
    from cognitive_vln.ip_hme import model
    layer = model.SparseRelationalLayer(24,3,3,.25)
    x = torch.randn(7,24,requires_grad=True)
    edges = torch.tensor([[0,2,2,4,5,6,0],[1,1,1,3,2,3,5]])
    types = torch.tensor([0,1,2,0,1,2,1])
    probe = torch.randn_like(x)
    def evaluate():
        torch.manual_seed(31)
        y = layer(x,edges,types)
        grads = torch.autograd.grad((y*probe).sum(),(x,*layer.parameters()))
        return y,grads,torch.rand(3)
    reference = evaluate()
    # Split three heads into two blocks, exercising a shorter tail block.
    monkeypatch.setattr(model,'_ATTENTION_BLOCK_BYTES',2*len(types)*8*x.element_size())
    monkeypatch.setattr(model,'_CHECKPOINT_BYTES',1)
    torch.testing.assert_close(evaluate(),reference)
    assert torch.isfinite(layer(x,edges[:,:0],types[:0])).all()
