"""Independent bottleneck pretraining, held-out evaluation and frozen probes.
Run with the project’s local MiniLM weights and explicit building split manifest.
No policy, images, simulator or GPT required. No labels are passed to the encoder.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from .model import IPHME
from .schema7 import FEATURE_VERSION, check_checkpoint_features
from .language import LanguageBackbone
from .dataset import load_manifest,generate_samples
from .train import encode_batch
from .losses import retrieval_loss
from .compression import SetDecoder,vocabulary,target_sets,objective,counterfactual_loss,reviewed_relevance

BASELINES=('ip_hme','full','topk','pool','random','null')

class FrozenLanguageCache(torch.nn.Module):
    """Frozen node text cache in CPU RAM, reusable over all epochs; no label keys."""
    def __init__(self,base):
        super().__init__(); self.base=base; self.dim=base.dim; self.memo={}; self.graph_memo={}
    def forward(self,texts):
        with torch.no_grad(): return self.base(texts)
    def node_embeddings(self,texts):
        missing=list(dict.fromkeys(t for t in texts if t not in self.memo))
        if missing:
            with torch.no_grad():
                for t,z in zip(missing,self.base.node_embeddings(missing)):
                    self.memo[t]=z.detach().cpu().clone()
        return torch.stack([self.memo[t] for t in texts]).to(next(self.base.parameters()).device)


def memory_for(model,out,batch,baseline,*,seed=0):
    """Same static backbone and query conditioning across compression baselines."""
    z=out['map_tokens']; b,k,d=z.shape
    if baseline=='ip_hme': return z,None
    if baseline=='null': return torch.zeros_like(z),None
    pad=batch['node_mask']; mem=out['conditioned_node_features']+out['condition'][:,None]
    if baseline=='full': return mem,pad
    vectors=[]; masks=[]
    for i in range(b):
        ix=torch.where(~pad[i])[0]; n=len(ix)
        if baseline=='topk': ix=ix[out['retrieval_logits'][i,ix].topk(min(k,n)).indices]
        elif baseline=='random':
            rng=torch.Generator(device='cpu').manual_seed(seed+i)
            ix=ix[torch.randperm(n,generator=rng)[:k].to(ix.device)]
        if baseline=='pool':
            # deterministic equal-count pooling, no learned map ID or order embedding
            chunks=torch.tensor_split(ix,min(k,n)); x=torch.stack([mem[i,c].mean(0) for c in chunks])
        else: x=mem[i,ix[:k]]
        vectors.append(F.pad(x,(0,0,0,k-len(x))))
        masks.append(torch.arange(k,device=z.device)>=len(x))
    return torch.stack(vectors),torch.stack(masks)


def grouped_batches(rows,batch_size,seed,*,paired=True,shuffle=True):
    """Keep same-instruction route positions together for counterfactual supervision."""
    if batch_size<1: raise ValueError('invalid batch size')
    rng=random.Random(seed)
    if not paired:
        order=list(rows)
        if shuffle: rng.shuffle(order)
        yield from (order[i:i+batch_size] for i in range(0,len(order),batch_size)); return
    groups=defaultdict(list)
    for row in rows: groups[(row['scene'],row['episode_id'],row['instruction'])].append(row)
    blocks=[]
    for group in groups.values():
        # Interleave early and late poses, rather than only near-identical offsets.
        group=sorted(group,key=lambda r:r['offset']); order=[]
        while group:
            order.append(group.pop(0))
            if group: order.append(group.pop())
        blocks.extend(order[i:i+batch_size] for i in range(0,len(order),batch_size))
    if shuffle: rng.shuffle(blocks)
    yield from blocks


def execute(model,decoder,backbone,rows,vocab,device,cfg,baseline,*,teacher=None,training=False,seed=0,target_cache=None):
    batch,positive,known,_,_=encode_batch(rows,backbone,device,graph_targets=False)
    out=model(**batch); mem,pad=memory_for(model,out,batch,baseline,seed=seed)
    if target_cache is None: target_cache={}
    targets=[target_sets(r,vocab,radius=cfg['local_radius_m'],cache=target_cache) for r in rows]
    pred=decoder(mem,pad); teacher_pred=None
    if teacher is not None:
        tm,td=teacher
        with torch.no_grad():
            tout=tm(**batch); tmem,tpad=memory_for(tm,tout,batch,'full'); teacher_pred=td(tmem,tpad)
    loss,metrics=objective(pred,targets,teacher_pred if training else None)
    aux=retrieval_loss(out['retrieval_logits'],positive,known)
    cf,pairs=counterfactual_loss(pred,rows,targets,margin=cfg['margin']) if baseline!='null' else (loss*0,0)
    # A/B/C/D must use the same supervision. Position-disabled controls are not
    # penalized with a logically impossible pose-discrimination margin.
    cf_weight=cfg['counterfactual_weight'] if model.mode not in ('static','instruction') else 0.
    if baseline=='null': aux=loss*0
    relevance,reviewed=reviewed_relevance(decoder,mem,pad,rows,vocab)
    total=loss+cfg['retrieval_weight']*aux+cf_weight*cf+cfg.get('reviewed_weight',.5)*relevance
    # Shuffle intervention uses exactly the same decoder, no retraining.
    swapped=None
    if not training and baseline=='ip_hme' and len(rows)>1:
        keep=[]; perm=list(range(len(rows)))
        for i,a in enumerate(rows):
            j=next((j for j,b in enumerate(rows) if j!=i and a['graph'] is b['graph'] and a['instruction']==b['instruction'] and targets[i]['task']['valid'] and targets[j]['task']['valid'] and set(targets[i]['task']['ids'])!=set(targets[j]['task']['ids']) and a['position']!=b['position']),None)
            if j is not None: perm[i]=j; keep.append(i)
        if keep:
            p=decoder(mem[perm],pad[perm] if pad is not None else None)
            _,swapped=objective({name:{k:v[keep] for k,v in item.items()} for name,item in p.items()},[targets[i] for i in keep])
            _,matched=objective({name:{k:v[keep] for k,v in item.items()} for name,item in pred.items()},[targets[i] for i in keep])
        else: matched=None
    else: matched=None
    return total,{'samples':len(rows),'loss':float(total.detach()),'decode_loss':float(loss.detach()),'retrieval_loss':float(aux.detach()),'counterfactual_loss':float(cf.detach()),'counterfactual_pairs':pairs,'sets':metrics,'reviewed_relevance':reviewed,'swapped':swapped,'matched':matched}


def aggregate(records):
    if not records: return None
    n=sum(r['samples'] for r in records)
    result={'samples':n,'counterfactual_pairs':sum(r['counterfactual_pairs'] for r in records)}
    for k in ('loss','decode_loss','retrieval_loss','counterfactual_loss'): result[k]=sum(r[k]*r['samples'] for r in records)/n
    reviewed={k:sum(r['reviewed_relevance'][k] for r in records) for k in records[0]['reviewed_relevance']}
    reviewed['accuracy']=reviewed['correct']/reviewed['known'] if reviewed['known'] else None
    den=2*reviewed['tp']+reviewed['fp']+reviewed['fn']; reviewed['f1']=2*reviewed['tp']/den if den else None
    result['reviewed_relevance']=reviewed
    for section in ('sets','matched','swapped'):
        sums=defaultdict(lambda:defaultdict(float))
        for row in records:
            for name,metrics in (row.get(section) or {}).items():
                for k,v in metrics.items(): sums[name][k]+=v
        out={}
        for name,m in sums.items():
            if not m: continue
            def ratio(x,y): return x/y if y else None
            p=ratio(m['matched_correct'],m['predictions']); r=ratio(m['matched_correct'],m['targets'])
            out[name]={**m,'precision':p,'recall':r,'f1':ratio(2*m['matched_correct'],m['predictions']+m['targets']),
                       'matched_coordinate_mae_m':ratio(m['coordinate_abs_m'],m['coordinate_count']),
                       'oracle_matched_topology_f1':ratio(2*m['link_tp'],2*m['link_tp']+m['link_fp']+m['link_fn']),
                       'end_to_end_topology_f1':ratio(2*m['e2e_link_tp'],2*m['e2e_link_tp']+m['e2e_link_fp']+m['e2e_link_fn'])}
        result[section]=out
    return result


def model_from(cfg,dim): return IPHME(text_dim=dim,**cfg['model'])
def decoder_from(cfg,vocab): return SetDecoder(cfg['model']['dim'],len(vocab),cfg['slots'],heads=cfg['model']['heads'])


def load_checkpoint(path,device):
    state=torch.load(path,map_location=device,weights_only=True)
    check_checkpoint_features(state)
    if state.get('protocol')!='ip-hme-compression-v2': raise ValueError('wrong pretraining checkpoint')
    return state


def wait_for_cuda_budget(device, budget_mib):
    """Wait between batches if other processes occupy the required GPU capacity."""
    if not budget_mib:
        return
    if budget_mib<0 or device.type!='cuda':
        raise ValueError('a positive CUDA budget requires a CUDA device')
    waiting=False
    while True:
        free,total=torch.cuda.mem_get_info(device)
        if budget_mib*2**20>total:
            raise ValueError('CUDA budget exceeds device capacity')
        # The budget covers this entire job. Include memory already held by our
        # allocator so long-running workers cannot block on their own cache.
        available=(free+torch.cuda.memory_reserved(device))//2**20
        if available>=budget_mib:
            if waiting:
                print(json.dumps({'cuda_ready_mib':available}),flush=True)
            return
        if not waiting:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            waiting=True
        print(json.dumps({'waiting_for_cuda_mib':budget_mib,'available_mib':available}),flush=True)
        time.sleep(30)


def run(args):
    cfg=json.loads(Path(args.config).read_text()); seed=cfg['seed']; random.seed(seed); torch.manual_seed(seed)
    patience=cfg.get('early_stopping_patience')
    if patience is not None and (type(patience) is not int or patience<1):
        raise ValueError('early_stopping_patience must be a positive integer')
    device=torch.device(args.device)
    budget=getattr(args,'cuda_budget_mib',0)
    if budget<0 or (budget and device.type!='cuda'):
        raise ValueError('a positive CUDA budget requires a CUDA device')
    manifest=load_manifest(args.manifest,official_proxy_holdout=args.official_proxy_holdout)
    def rows_for(split,ann,ref,labels=None):
        started = time.perf_counter()
        print(json.dumps({'preparing_samples':split,'buildings':len(manifest[split])}),flush=True)
        rows,audit=generate_samples(manifest[split],ann,ref,split=split,stride=cfg['stride'],labels_path=labels)
        counts={scene:0 for scene in manifest[split]}
        for row in rows: counts[row['scene']]+=1
        audit['samples_by_scene']=counts
        print(json.dumps({split:audit,'preparation_seconds':time.perf_counter()-started}),flush=True)
        if 0 in counts.values():
            raise ValueError(f'no supported examples for some {split} buildings: {counts}')
        return rows,audit
    train,ta=rows_for('train',args.train_annotation,args.train_reference,args.train_labels)
    val,va=rows_for('val',args.val_annotation,args.val_reference,args.val_labels)
    if not train or not val: raise ValueError('nonempty building-disjoint train and validation required')
    vocab=vocabulary([v['graph'] for v in manifest['train'].values()])
    if cfg['slots']['goal']!=1: raise ValueError('goal decoder needs one slot')
    wait_for_cuda_budget(device,budget)
    base=LanguageBackbone(args.weights,unfreeze_top=0).to(device).eval()
    model=model_from(cfg,base.dim).to(device); decoder=decoder_from(cfg,vocab).to(device)
    buildings={s:sorted(manifest[s]) for s in manifest}
    if args.probe:
        state=load_checkpoint(args.probe,device)
        if state['config']['model']!=cfg['model'] or state['vocabulary']!=vocab or state['baseline']!=args.baseline or state['buildings']!=buildings: raise ValueError('probe model/vocabulary/baseline mismatch')
        model.load_state_dict(state['model']); base.load_state_dict(state['backbone']); model.requires_grad_(False); model.eval()
    backbone=FrozenLanguageCache(base)
    teacher=None
    if args.teacher:
        if args.probe or args.baseline!='ip_hme': raise ValueError('teacher only for encoder training')
        state=load_checkpoint(args.teacher,device)
        if state['vocabulary']!=vocab or state['baseline']!='full' or state['buildings']!=buildings: raise ValueError('teacher must be full-map with same training vocabulary')
        if state['config']['model']['mode']!=cfg['model']['mode']: raise ValueError('teacher condition mismatch')
        if not all(torch.equal(v,state['backbone'][k]) for k,v in base.state_dict().items()): raise ValueError('teacher backbone mismatch')
        tm=model_from(state['config'],base.dim).to(device); td=decoder_from(state['config'],vocab).to(device)
        tm.load_state_dict(state['model']); td.load_state_dict(state['decoder']); tm.requires_grad_(False).eval(); td.requires_grad_(False).eval(); teacher=(tm,td)
    params=[p for m in (model,decoder) for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg['learning_rate']); root=Path(args.output); root.mkdir(parents=True,exist_ok=False)
    target_cache={}
    hist=[]; best=float('inf'); best_epoch=0
    for epoch in range(cfg['epochs']):
        model.train(not bool(args.probe)); decoder.train(); records=[]
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        seen = 0
        for rows in grouped_batches(train,cfg['batch_size'],seed+epoch):
            wait_for_cuda_budget(device,budget)
            opt.zero_grad(set_to_none=True)
            loss,metrics=execute(model,decoder,backbone,rows,vocab,device,cfg,args.baseline,teacher=teacher,training=True,seed=seed,target_cache=target_cache)
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step(); records.append(metrics)
            seen += len(rows)
            if len(records)==1 or len(records)%100==0:
                progress = dict(epoch=epoch+1,batch=len(records),batch_loss=metrics['loss'],samples=seen)
                if device.type=='cuda':
                    torch.cuda.synchronize(device)
                    progress.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device)//2**20,
                                    peak_reserved_mib=torch.cuda.max_memory_reserved(device)//2**20)
                progress['samples_per_second'] = seen / (time.perf_counter()-started)
                print(json.dumps(progress),flush=True)
        model.eval(); decoder.eval(); vr=[]
        with torch.no_grad():
            for rows in grouped_batches(val,cfg['batch_size'],seed,shuffle=False):
                wait_for_cuda_budget(device,budget)
                _,m=execute(model,decoder,backbone,rows,vocab,device,cfg,args.baseline,seed=seed,target_cache=target_cache); vr.append(m)
        epoch_report={'epoch':epoch+1,'train':aggregate(records),'validation':aggregate(vr)}; hist.append(epoch_report)
        state={'protocol':'ip-hme-compression-v2','feature_version':FEATURE_VERSION,'model':model.state_dict(),'decoder':decoder.state_dict(),'backbone':base.state_dict(),'config':cfg,'vocabulary':vocab,'baseline':args.baseline,'epoch':epoch+1,'probe':bool(args.probe),'buildings':buildings,'official_proxy_holdout':args.official_proxy_holdout}
        score=epoch_report['validation']['decode_loss']
        if not math.isfinite(score): raise RuntimeError('nonfinite validation decode loss')
        torch.save(state,root/'last.pt')
        if score<best:
            best=score; best_epoch=epoch+1
            torch.save(state,root/'best.pt')
        stale=epoch+1-best_epoch
        stop=patience is not None and stale>=patience and epoch+1<cfg['epochs']
        report={'config':cfg,'baseline':args.baseline,'frozen_probe':bool(args.probe),'official_proxy_holdout':args.official_proxy_holdout,'teacher':args.teacher,'parameters':{'map':model.num_parameters(),'decoder':sum(p.numel() for p in decoder.parameters()),'language':sum(p.numel() for p in base.parameters())},'train_audit':ta,'val_audit':va,'buildings':state['buildings'],'history':hist}
        report.update(best_epoch=best_epoch,early_stopped=stop,cuda_budget_mib=budget)
        (root/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(epoch_report),flush=True)
        if stop:
            print(json.dumps({'early_stopping':{'best_epoch':best_epoch,'stale_epochs':stale,'best_decode_loss':best}}),flush=True)
            break
    if args.test_annotation or args.test_reference:
        if not args.test_annotation or not args.test_reference: raise ValueError('both test files required')
        test,ts=rows_for('test',args.test_annotation,args.test_reference,args.test_labels)
        if not test: raise ValueError('empty test set')
        state=load_checkpoint(root/'best.pt',device); model.load_state_dict(state['model']); decoder.load_state_dict(state['decoder']); model.eval(); decoder.eval(); tr=[]
        with torch.no_grad():
            for rows in grouped_batches(test,cfg['batch_size'],seed,shuffle=False):
                wait_for_cuda_budget(device,budget)
                _,m=execute(model,decoder,backbone,rows,vocab,device,cfg,args.baseline,seed=seed,target_cache=target_cache); tr.append(m)
        report['test_audit']=ts; report['test']=aggregate(tr); (root/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    for name in ('config','manifest','train-annotation','train-reference','val-annotation','val-reference','weights','output'): p.add_argument('--'+name,required=True)
    for name in ('train-labels','val-labels','test-annotation','test-reference','test-labels','teacher','probe'): p.add_argument('--'+name)
    p.add_argument('--cuda-budget-mib',type=int,default=0,help='Wait for this much total GPU capacity including our own allocator, in MiB')
    p.add_argument('--official-proxy-holdout',action='store_true',help='offline representation evaluation ONLY on disjoint official TRAIN buildings'); p.add_argument('--baseline',choices=BASELINES,default='ip_hme'); p.add_argument('--device',default='cpu')
    run(p.parse_args())

if __name__=='__main__': main()
