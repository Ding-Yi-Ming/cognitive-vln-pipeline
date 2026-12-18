import copy
import json
import pytest
torch = pytest.importorskip("torch")
from cognitive_vln.ip_hme import IPHME,tensorize
from cognitive_vln.ip_hme.query import prepare_query
from cognitive_vln.ip_hme.compression import SetDecoder,target_sets,vocabulary,objective,counterfactual_loss,set_loss
from cognitive_vln.ip_hme.pretrain import execute,aggregate,memory_for,grouped_batches
from test_ip_hme import data,threads,inputs

class Stub(torch.nn.Module):
    """Deterministic test double, NOT pretrained MiniLM."""
    dim=384
    def forward(self,texts):
        a=[]
        for t in texts:
            gen=torch.Generator().manual_seed(sum((i+1)*ord(c) for i,c in enumerate(t)))
            a.append(torch.randn(4,self.dim,generator=gen))
        return torch.stack(a),torch.zeros(len(a),4,dtype=torch.bool)
    def node_embeddings(self,texts): return self(texts)[0].mean(1)

def rows_for(data):
    g=tensorize(data); r1=g.lookup['region','r1']; r2=g.lookup['region','r2']; r3=g.lookup['region','r3']; goal=g.lookup['geometry','c']
    rows=[]
    for off,pos,positives in [(0,[0,0,0],{r1,r2}),(1,[2,0,0],{r2})]:
        rows.append(dict(scene='s',episode_id='1',offset=off,instruction='go to chair',position=pos,heading=0.,graph=g,
                         query=prepare_query(g,'go to chair',pos,0.),positive=positives,known={r1,r2,r3},goal_node=goal))
    return rows,vocabulary([g])

CFG=dict(local_radius_m=5.,margin=.2,counterfactual_weight=.2,retrieval_weight=.2)
SLOTS=dict(global_=8,task=4,local=8,goal=1); SLOTS['global']=SLOTS.pop('global_')

def test_direct_gradient_through_all_readers(data):
    rows,vocab=rows_for(data); model=IPHME(dim=32,dropout=0,relative_geometry=True,learned_candidates=2); dec=SetDecoder(32,len(vocab),SLOTS)
    cfg={**CFG,'retrieval_weight':0.,'counterfactual_weight':0.}
    loss,m=execute(model,dec,Stub(),rows,vocab,'cpu',cfg,'ip_hme',training=True)
    loss.backward()
    for name,r in model.readers.items(): assert r.map_attn.in_proj_weight.grad.abs().sum()>0,name
    assert model.branch_gate[-1].weight.grad.abs().sum()>0
    assert model.relative_proj[0].weight.grad.abs().sum()>0
    assert m['counterfactual_pairs']==2

@pytest.mark.parametrize('mode,ignored',[('static',True),('instruction',True),('position',False),('joint',False)])
def test_relative_isolation(data,mode,ignored):
    x=inputs(tensorize(data)); model=IPHME(dim=32,mode=mode,relative_geometry=True,learned_candidates=2,dropout=0).eval()
    with torch.no_grad():
        y=model(**x)['map_tokens']; x['relative_node_features']+=torch.randn_like(x['relative_node_features']); z=model(**x)['map_tokens']
    assert torch.allclose(y,z)==ignored

def test_labels_and_oov(data):
    rows,vocab=rows_for(data); t=target_sets(rows[0],vocab)
    assert t['task']['valid'] and len(t['task']['ids'])==2
    assert t['goal']['valid']; assert len(t['local']['ids'])>0
    row={**rows[0],'known':set()}; assert not target_sets(row,vocab)['task']['valid']
    t2=target_sets(rows[0],['<empty>','<unknown>']); assert (t2['global']['class']==1).all()
    p={'logits':torch.tensor([[0.,9.]]),'xyz':t2['global']['xyz'][:1]}
    _,m=set_loss(p,t2['global']); assert m['matched_correct']==0 and m['overflow']>0

def test_teacher_and_baselines(data):
    rows,vocab=rows_for(data); model=IPHME(dim=32,dropout=0,relative_geometry=True); dec=SetDecoder(32,len(vocab),SLOTS)
    teacher=copy.deepcopy(model).eval().requires_grad_(False); td=copy.deepcopy(dec).eval().requires_grad_(False)
    for mode in ('ip_hme','full','topk','pool','random','null'):
        loss,metrics=execute(model,dec,Stub(),rows,vocab,'cpu',CFG,mode,training=True,teacher=(teacher,td) if mode=='ip_hme' else None)
        assert torch.isfinite(loss); loss.backward(); model.zero_grad(); dec.zero_grad()
    assert all(p.grad is None for p in teacher.parameters())
    with torch.no_grad(): _,m=execute(model.eval(),dec.eval(),Stub(),rows,vocab,'cpu',CFG,'ip_hme')
    assert m['swapped'] is not None and m['matched'] is not None
    assert aggregate([m])['sets']['task']['targets']==3

def test_perfect_set_and_topology():
    target={'ids':[4,7],'class':torch.tensor([2,3]),'xyz':torch.tensor([[0.,0,0],[2.,0,0]]),'regions':torch.tensor([True,True]),'links':{(4,7)},'valid':True}
    p={'logits':torch.tensor([[0.,0.,0.,10.],[0.,0.,10.,0.],[10.,0.,0.,0.]]),'xyz':torch.tensor([[2.,0,0],[0.,0,0],[8.,8,8.]]),'links':torch.tensor([[0.,-10.,0.],[10.,0.,0.],[0.,0.,0.]])}
    _,m=set_loss(p,target); assert m['matched_correct']==2 and m['link_tp']==1 and m['link_fp']==0

def test_grouped_pairs(data):
    rows,v=rows_for(data); b=list(grouped_batches(rows,2,173)); assert len(b)==1 and len(b[0])==2

def test_tiny_overfit(data):
    rows,vocab=rows_for(data); model=IPHME(dim=32,dropout=0,relative_geometry=True,learned_candidates=2); dec=SetDecoder(32,len(vocab),SLOTS)
    opt=torch.optim.AdamW(list(model.parameters())+list(dec.parameters()),lr=.003)
    model.train(); dec.train(); before=None
    for i in range(40):
        opt.zero_grad(); loss,m=execute(model,dec,Stub(),rows,vocab,'cpu',CFG,'ip_hme',training=True)
        if i==0: before=float(loss.detach())
        loss.backward(); opt.step()
    assert float(loss.detach())<before*.65
    print(json.dumps({'synthetic_overfit_initial':before,'synthetic_overfit_final':float(loss.detach()),'iterations':40,'metrics':aggregate([m])}))

def test_reviewed_relevance_only(data):
    from cognitive_vln.ip_hme.compression import reviewed_relevance
    rows,vocab=rows_for(data); o=rows[0]['graph'].lookup['object','chair']; rows[0]['known'].add(o); rows[0]['positive'].add(o); rows[0]['reviewed']={o}
    decoder=SetDecoder(32,len(vocab),SLOTS); tokens=torch.randn(2,48,32,requires_grad=True)
    l,m=reviewed_relevance(decoder,tokens,None,rows,vocab); l.backward()
    assert m['known']==1 and m['positives']==1 and tokens.grad[0].abs().sum()>0 and tokens.grad[1].abs().sum()==0

def test_end_to_end_cli_checkpoint_probe_teacher(tmp_path,data,monkeypatch):
    from argparse import Namespace
    from cognitive_vln.ip_hme import pretrain
    class Language(Stub):
        def __init__(self,*a,**k): super().__init__(); self.dummy=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
    monkeypatch.setattr(pretrain,'LanguageBackbone',Language)
    manifest={}
    for split,scene in [('train','a'),('val','b'),('test','c')]:
        payload=copy.deepcopy(data); payload['source']['scene']=f'mp3d/{scene}/{scene}.glb'
        path=tmp_path/f'{scene}.json'; path.write_text(json.dumps(payload)); manifest[split]=[{'scene':scene,'map':path.name}]
        (tmp_path/f'{split}-ann.json').write_text(json.dumps({'episodes':[{'episode_id':1,'scene_id':f'mp3d/{scene}/{scene}.glb','start_position':[0,0,0],'start_rotation':[0,0,0,1],'instruction':{'instruction_text':'go to chair'}}]}))
        (tmp_path/f'{split}-ref.json').write_text(json.dumps({'1':{'locations':[[0,0,0],[2,0,0],[3,0,0]]}}))
    (tmp_path/'manifest.json').write_text(json.dumps(manifest)); cfg={**CFG,'seed':173,'stride':1,'epochs':1,'batch_size':3,'learning_rate':.001,'slots':SLOTS,'model':{'dim':32,'heads':4,'mode':'joint','relative_geometry':True,'learned_candidates':2}}
    (tmp_path/'cfg.json').write_text(json.dumps(cfg))
    args=dict(config=str(tmp_path/'cfg.json'),manifest=str(tmp_path/'manifest.json'),weights='stub',device='cpu',official_proxy_holdout=False,probe=None,teacher=None)
    for split in ('train','val','test'):
        args[f'{split}_annotation']=str(tmp_path/f'{split}-ann.json'); args[f'{split}_reference']=str(tmp_path/f'{split}-ref.json'); args[f'{split}_labels']=None
    pretrain.run(Namespace(**args,baseline='full',output=str(tmp_path/'teacher')))
    args['teacher']=str(tmp_path/'teacher'/'best.pt'); pretrain.run(Namespace(**args,baseline='ip_hme',output=str(tmp_path/'student')))
    args['teacher']=None; args['probe']=str(tmp_path/'student'/'best.pt'); pretrain.run(Namespace(**args,baseline='ip_hme',output=str(tmp_path/'probe')))
    a=pretrain.load_checkpoint(tmp_path/'student'/'best.pt','cpu'); b=pretrain.load_checkpoint(tmp_path/'probe'/'best.pt','cpu')
    assert all(torch.equal(x,b['model'][k]) for k,x in a['model'].items())
    assert json.loads((tmp_path/'probe'/'report.json').read_text())['test']['samples']>0


def test_validation_patience_resets_and_retains_best(tmp_path,data,monkeypatch):
    from argparse import Namespace
    from cognitive_vln.ip_hme import pretrain
    class Language(Stub):
        def __init__(self,*a,**k):
            super().__init__()
            self.dummy=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
    rows,_=rows_for(data)
    def samples(buildings,*args,**kwargs):
        return [dict(r,scene=next(iter(buildings))) for r in rows],{}
    def manifest(*args,**kwargs):
        return {s:{s:{'graph':rows[0]['graph']}} for s in ('train','val')}
    scores=iter([2.,3.,1.,1.,2.])
    def controlled(*args,**kwargs):
        loss,metrics=execute(*args,**kwargs)
        if not kwargs.get('training'):
            metrics['decode_loss']=next(scores)
        return loss,metrics
    monkeypatch.setattr(pretrain,'LanguageBackbone',Language)
    monkeypatch.setattr(pretrain,'load_manifest',manifest)
    monkeypatch.setattr(pretrain,'generate_samples',samples)
    monkeypatch.setattr(pretrain,'execute',controlled)
    cfg=dict(CFG,seed=173,stride=1,epochs=8,batch_size=2,learning_rate=.001,slots=SLOTS,
             model=dict(dim=32,heads=4,mode='joint'),early_stopping_patience=2)
    path=tmp_path/'cfg.json'; root=tmp_path/'out'
    args=Namespace(config=path,output=root,baseline='ip_hme',device='cpu',manifest=None,
                   official_proxy_holdout=True,probe=None,teacher=None,weights='stub',
                   train_annotation=None,train_reference=None,train_labels=None,
                   val_annotation=None,val_reference=None,val_labels=None,test_annotation=None,test_reference=None)
    path.write_text(json.dumps(dict(cfg,early_stopping_patience=0)))
    with pytest.raises(ValueError,match='early_stopping_patience'):
        pretrain.run(args)
    path.write_text(json.dumps(cfg))
    pretrain.run(args)
    report=json.loads((root/'report.json').read_text())
    assert report['early_stopped'] and report['best_epoch']==3 and len(report['history'])==5
    assert pretrain.load_checkpoint(root/'last.pt','cpu')['epoch']==5
    assert pretrain.load_checkpoint(root/'best.pt','cpu')['epoch']==3


def test_shared_cuda_budget(monkeypatch,capsys):
    from contextlib import nullcontext
    from cognitive_vln.ip_hme import pretrain
    device=torch.device('cuda:0')
    mib=2**20
    capacity=iter([4,7,9])
    calls=[]
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda dev:(next(capacity)*mib,20*mib))
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda dev:3*mib)
    monkeypatch.setattr(torch.cuda,'device',lambda dev:nullcontext())
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:calls.append('release'))
    monkeypatch.setattr(pretrain.time,'sleep',lambda n:calls.append(n))
    pretrain.wait_for_cuda_budget(torch.device('cpu'),0)
    pretrain.wait_for_cuda_budget(device,12)
    assert calls==['release',30,30]
    assert 'cuda_ready_mib' in capsys.readouterr().out
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda dev:(1*mib,10*mib))
    with pytest.raises(ValueError,match='capacity'):
        pretrain.wait_for_cuda_budget(device,12)
    with pytest.raises(ValueError,match='CUDA device'):
        pretrain.wait_for_cuda_budget(torch.device('cpu'),12)


def test_target_cache_keeps_route_labels_separate(data):
    rows,vocab = rows_for(data)
    cache = {}
    a = target_sets(rows[0],vocab,cache=cache)
    other = dict(rows[0],positive=set(),goal_node=None)
    b = target_sets(other,vocab,cache=cache)
    assert a['global'] is b['global'] and a['local'] is b['local']
    assert a['task']['ids'] and not b['task']['ids']
    assert a['goal']['valid'] and not b['goal']['valid']
    assert not target_sets(dict(other,known=set()),vocab,cache=cache)['task']['valid']
    assert len(target_sets(other,vocab,cache=cache,radius=1.)['local']['ids']) < len(a['local']['ids'])
    unseen = target_sets(other,vocab[:2],cache=cache)
    assert (unseen['global']['class']==1).all()


def test_batched_matching_ragged_teacher_and_counterfactual(data):
    from cognitive_vln.ip_hme.compression import _assigned_loss
    rows,vocab = rows_for(data)
    rows.append(dict(rows[1],position=[3.,0.,0.],positive=set()))
    targets = [target_sets(r,vocab) for r in rows]
    # Two, one and zero references against one student slot, two teacher slots.
    refs = [t['task'] for t in targets]
    logits = torch.randn(3,1,len(vocab),requires_grad=True)
    xyz = torch.randn(3,1,3,requires_grad=True)
    pred = dict(logits=logits,xyz=xyz)
    teacher = dict(logits=torch.zeros(3,2,len(vocab)),xyz=torch.zeros(3,2,3))
    for i,t in enumerate(refs):
        n = len(t['ids'])
        teacher['logits'][i,range(n),t['class']] = 10.
        teacher['xyz'][i,:n] = t['xyz']
    def row(output,i):
        return {k:v[i] for k,v in output.items()}
    actual,metrics = _assigned_loss(pred,refs,teacher=teacher)
    assert metrics['overflow']==1 and metrics['valid_sets']==3 and metrics['targets']==3
    expected = torch.stack([set_loss(row(pred,i),t,teacher=row(teacher,i))[0] for i,t in enumerate(refs)])
    torch.testing.assert_close(actual,expected)
    cf,count = counterfactual_loss({'task':pred},rows,targets)
    pairs = []
    for i,t in enumerate(refs):
        for j in range(len(rows)):
            if i!=j:
                own = set_loss(row(pred,i),t)[0]
                swapped = set_loss(row(pred,j),t)[0]
                pairs.append(torch.relu(.2+own-swapped))
    assert count==len(pairs)==6
    reference = torch.stack(pairs).mean()
    torch.testing.assert_close(cf,reference)
    torch.testing.assert_close(torch.autograd.grad(actual.mean()+cf,(logits,xyz)),
                               torch.autograd.grad(expected.mean()+reference,(logits,xyz)))


def test_graph_embeddings_reused_only_for_frozen_text(data,monkeypatch):
    from cognitive_vln.ip_hme.pretrain import FrozenLanguageCache
    from cognitive_vln.ip_hme.train import encode_batch
    rows,_ = rows_for(data)
    base = Stub()
    base.dummy = torch.nn.Parameter(torch.zeros(1),requires_grad=False)
    frozen = FrozenLanguageCache(base)
    first = encode_batch(rows,frozen,'cpu',graph_targets=False)[0]['node_text']
    monkeypatch.setattr(frozen,'node_embeddings',lambda texts:pytest.fail('re-encoding a cached map'))
    again = encode_batch(rows,frozen,'cpu',graph_targets=False)[0]['node_text']
    torch.testing.assert_close(first,again)
    assert again.stride(0)==0
    base.dummy.requires_grad_(True)
    monkeypatch.setattr(base,'node_embeddings',lambda texts:base.dummy.expand(len(texts),384))
    for _ in range(2):
        batch = encode_batch(rows,base,'cpu',graph_targets=False)[0]
        assert torch.autograd.grad(batch['node_text'].sum(),base.dummy)[0].item()==batch['node_text'].numel()
