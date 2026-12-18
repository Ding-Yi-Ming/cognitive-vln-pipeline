"""Standalone warm-up training and validation. Never changes the navigation pipeline.

A/B/C/D/E/F use the same seed, manifest, language model and output budget.
A genuine downstream policy is required for L_nav; this entry point does not
pretend retrieval accuracy is VLN success.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from pathlib import Path
import torch
from .model import IPHME
from .schema7 import FEATURE_VERSION, check_checkpoint_features
from .dataset import load_manifest,generate_samples,collate_samples
from .language import LanguageBackbone
from .query import node_text,prepare_query
from .losses import retrieval_loss,graph_loss,navigation_loss


def encode_batch(rows,backbone,device,*,node_chunk=128,graph_targets=True):
    batch,pos,known,pairs,labels=collate_samples(rows,graph_targets=graph_targets)
    text,pad=backbone([r['instruction'] for r in rows]); b,n=batch['node_mask'].shape
    # Only the frozen pretrainer supplies a persistent CPU cache. A trainable
    # text backbone must rebuild embeddings and their gradient graph each step.
    cache = getattr(backbone, 'graph_memo', None)
    encoded = {}
    for graph in (r['graph'] for r in rows):
        key = id(graph)
        if key in encoded:
            continue
        if cache is not None and key in cache and cache[key][0] is graph:
            z = cache[key][1].to(device)
        else:
            texts = [node_text(x) for x in graph.records]
            z = torch.cat([backbone.node_embeddings(texts[i:i+node_chunk])
                           for i in range(0,len(texts),node_chunk)])
            if cache is not None:
                cache[key] = (graph, z.detach().cpu())
        encoded[key] = z if n==len(z) else torch.nn.functional.pad(z,(0,0,0,n-len(z)))
    if len(encoded)==1:
        node = next(iter(encoded.values())).expand(b,-1,-1)
    else:
        node = torch.stack([encoded[id(r['graph'])] for r in rows])
    batch.update(instruction_tokens=text,instruction_mask=pad,node_text=node)
    return {k:v.to(device) for k,v in batch.items()},pos.to(device),known.to(device),pairs.to(device),labels.to(device)


def step(model,backbone,rows,device,*,graph_weight=.1,policy=None,nav_weight=1.,training=True):
    batch,positive,known,pairs,labels=encode_batch(rows,backbone,device)
    # Deterministic holdout of complete unordered edge pairs, both directions.
    if training and pairs.shape[1]:
        # Mask all parallel edges for these pairs, so a reverse or other typed
        # message does not directly reveal the held-out relation.
        n=batch['node_mask'].numel(); a,c=pairs
        key=torch.minimum(a,c)*n+torch.maximum(a,c)
        unique=torch.unique(key); held=unique[::5]
        ea,ec=batch['edge_index']; allkey=torch.minimum(ea,ec)*n+torch.maximum(ea,ec)
        keep=~torch.isin(allkey,held); select=torch.isin(key,held)
        batch['edge_index']=batch['edge_index'][:,keep]; batch['edge_type']=batch['edge_type'][keep]
        pairs,labels=pairs[:,select],labels[select]
    out=model(**batch)
    retrieval=retrieval_loss(out['retrieval_logits'],positive,known)
    graph=graph_loss(model,out['static_node_features'],pairs,labels) if training else retrieval*0
    loss=retrieval+graph_weight*graph
    nav=None
    if policy is not None:
        # Fixed policy adapter contract: score flattened per-map graph nodes from
        # map tokens and the inference-only batch; the labels never enter policy.
        if any(p.requires_grad for p in policy.parameters()):
            raise ValueError('downstream policy must be frozen')
        policy.eval()
        logits=policy(out['map_tokens'],batch)
        if logits.shape!=batch['node_mask'].shape: raise ValueError('policy must return [B,N] candidate logits')
        target=torch.tensor([r['waypoint'] if r['waypoint'] is not None else -1 for r in rows],device=device)
        nav=navigation_loss(logits.masked_fill(batch['node_mask'],-torch.inf),target); loss=loss+nav_weight*nav
    valid=positive.any(1)
    # Full score recall and actual reader candidate/importance retention separately.
    k=min(10,positive.shape[1]); top=out['retrieval_logits'].topk(k,dim=1).indices
    attended=out['node_importance']>0
    # Top-k reader ranking is separate from mere nonzero attention coverage.
    importance_top=out['node_importance'].masked_fill(batch['node_mask'],-torch.inf).topk(k,dim=1).indices
    distant=positive.clone()
    for i,r in enumerate(rows):
        for j,bound in r['graph'].geometry_bindings.items():
            near=any(r['query']['graph_distances'].get(g,float('inf'))<=5 for g in bound)
            if near or not bound: distant[i,j]=False
    metrics={'loss':float(loss.detach()),'retrieval_loss':float(retrieval.detach()),'graph_loss':float(graph.detach()),
             'labelled_samples':int(valid.sum()),'positive_count':int(positive.sum()),
             'retrieved_positive':int(positive.gather(1,top).sum()),'attended_positive':int((positive&attended).sum()),
             'distant_positive':int(distant.sum()),'attended_distant':int((distant&attended).sum()),
             'reader_top_positive':int(positive.gather(1,importance_top).sum()),
             'reader_top_distant':int(distant.gather(1,importance_top).sum())}
    if nav is not None: metrics['nav_loss']=float(nav.detach())
    return loss,metrics


def perturb_samples(rows,radius_m,heading_deg,seed):
    """Deterministic planar pose noise; labels remain the original reference labels."""
    perturbed=[]; unsupported=0
    for row in rows:
        rng=random.Random(f"{seed}:{row['scene']}:{row['episode_id']}:{row['offset']}")
        theta=rng.uniform(0,2*math.pi); radius=radius_m*math.sqrt(rng.random())
        x,y,z=row['position']; pos=[x+radius*math.cos(theta),y,z+radius*math.sin(theta)]
        heading=row['heading']+math.radians(rng.uniform(-heading_deg,heading_deg))
        try: q=prepare_query(row['graph'],row['instruction'],pos,heading)
        except ValueError: unsupported+=1; continue
        perturbed.append({**row,'position':pos,'heading':heading,'query':q})
    return perturbed,unsupported


def run(args):
    cfg=json.loads(Path(args.config).read_text()); seed=int(cfg.get('seed',173)); random.seed(seed); torch.manual_seed(seed)
    device=torch.device(args.device); outdir=Path(args.output); outdir.mkdir(parents=True,exist_ok=False)
    manifest=load_manifest(args.manifest)
    training,audit=generate_samples(manifest['train'],args.train_annotation,args.train_reference,split='train',stride=cfg['stride'],labels_path=args.train_labels)
    if not training or not any(r['positive'] and (r['known']-r['positive']) for r in training):
        raise ValueError('no usable multi-positive retrieval supervision')
    validation=[]; val_audit=None
    if args.val_annotation and args.val_reference:
        validation,val_audit=generate_samples(manifest['val'],args.val_annotation,args.val_reference,split='val',stride=cfg['stride'],labels_path=args.val_labels)
        if not validation: raise ValueError('empty validation set')
    backbone=LanguageBackbone(args.weights,unfreeze_top=cfg.get('unfreeze_top',0)).to(device)
    model=IPHME(text_dim=backbone.dim,**cfg['model']).to(device)
    if args.resume_weights:
        state=torch.load(args.resume_weights,map_location=device,weights_only=True)
        check_checkpoint_features(state)
        model.load_state_dict(state['model']); backbone.load_state_dict(state['backbone'])
    optim=torch.optim.AdamW([{'params':model.parameters(),'lr':cfg['learning_rate']},
                             {'params':[p for p in backbone.parameters() if p.requires_grad],'lr':cfg['backbone_learning_rate']}])
    history=[]
    for epoch in range(cfg['epochs']):
        model.train(); backbone.train(); random.Random(seed+epoch).shuffle(training)
        rows=[]
        for start in range(0,len(training),cfg['batch_size']):
            optim.zero_grad(set_to_none=True)
            loss,m=step(model,backbone,training[start:start+cfg['batch_size']],device,graph_weight=cfg['graph_weight'])
            if not torch.isfinite(loss): raise RuntimeError('non-finite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_([p for group in optim.param_groups for p in group['params']],1.); optim.step(); rows.append(m)
        model.eval(); backbone.eval(); v=[]
        with torch.no_grad():
            for start in range(0,len(validation),cfg['batch_size']):
                _,m=step(model,backbone,validation[start:start+cfg['batch_size']],device,training=False); v.append(m)
        record={'epoch':epoch+1,'train':summarize(rows),'validation':summarize(v)}
        if validation and epoch+1==cfg['epochs']:
            record['pose_perturbation']=[]
            for noise in cfg.get('pose_noise',[]):
                perturbed,unsupported=perturb_samples(validation,noise['radius_m'],noise['heading_deg'],seed)
                metrics=[]
                with torch.no_grad():
                    for start in range(0,len(perturbed),cfg['batch_size']):
                        _,m=step(model,backbone,perturbed[start:start+cfg['batch_size']],device,training=False); metrics.append(m)
                record['pose_perturbation'].append({**noise,'total':len(validation),'unsupported':unsupported,'supported_metrics':summarize(metrics)})
        history.append(record)
        print(json.dumps(record),flush=True)
        torch.save({'feature_version':FEATURE_VERSION,'model':model.state_dict(),'backbone':backbone.state_dict(),'config':cfg,'epoch':epoch+1},outdir/'weights.pt')
        (outdir/'report.json').write_text(json.dumps({'config':cfg,'parameters':{'map':model.num_parameters(),'backbone':sum(p.numel() for p in backbone.parameters())},'train_audit':audit,'val_audit':val_audit,'history':history},indent=2))


def summarize(rows):
    if not rows: return None
    sums={k:sum(r[k] for r in rows) for k in rows[0]}
    for k in ('loss','retrieval_loss','graph_loss','nav_loss'):
        if k in sums: sums[k]/=len(rows)
    for name,num,den in [('recall_at_10','retrieved_positive','positive_count'),('reader_retention','attended_positive','positive_count'),('distant_retention','attended_distant','distant_positive'),('reader_recall_at_10','reader_top_positive','positive_count'),('reader_distant_recall_at_10','reader_top_distant','distant_positive')]:
        sums[name]=sums[num]/sums[den] if sums[den] else None
    return sums


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--manifest',required=True)
    p.add_argument('--train-annotation',required=True); p.add_argument('--train-reference',required=True); p.add_argument('--train-labels')
    p.add_argument('--val-annotation'); p.add_argument('--val-reference'); p.add_argument('--val-labels')
    p.add_argument('--weights',required=True); p.add_argument('--resume-weights'); p.add_argument('--output',required=True); p.add_argument('--device',default='cpu')
    args=p.parse_args()
    if bool(args.val_annotation)!=bool(args.val_reference): p.error('provide both validation files')
    run(args)

if __name__=='__main__': main()
