"""Structured, bottleneck-only decoding for independent map pretraining.

The decoder takes only tokens and their padding mask. Matching and all map
identities stay on the supervision side. Sets describe recorded map facts,
not unobserved physical truth. Task set is the supported remaining region proxy.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .schema7 import recorded_semantic_fact

BRANCHES = ('global', 'task', 'local', 'goal')


def category(record):
    k = record['kind']
    if k in ('geometry', 'portal'): return k
    label = record['category'] or record['label'] or record['name']
    return f'{k}:{str(label).strip().lower()}' if label else None


def eligible(record):
    k = record['kind']
    if record['position'] is None or category(record) is None: return False
    if k == 'geometry': return True
    if k == 'portal': return record['raw_record'].get('binding_status') == 'verified_crossing'
    if k in ('region','object'):
        return recorded_semantic_fact(record)
    return False


def vocabulary(graphs):
    return ['<empty>', '<unknown>'] + sorted({category(r) for g in graphs for r in g.records if eligible(r)})


def region_links(graph):
    # directed edges of the observed region graph, not physical reachability.
    links=set()
    for a, neighbors in graph.adjacency.items():
        for b,_ in neighbors:
            for x in graph.memberships[a]:
                for y in graph.memberships[b]:
                    if x!=y and eligible(graph.records[x]) and eligible(graph.records[y]): links.add((x,y))
    return links


def target_sets(row, vocab, *, radius=5.):
    """Targets independent of Reader candidate masks; unknown task labels are masked."""
    g=row['graph']; ids={s:i for i,s in enumerate(vocab)}
    confirmed={i for i,r in enumerate(g.records) if eligible(r)}
    regions={i for i in confirmed if g.records[i]['kind']=='region'}
    # Only emit a region set if every eligible region has a known proxy label.
    task_valid=bool(regions) and regions.issubset(row['known'])
    global_ids=sorted(i for i in confirmed if g.records[i]['kind']!='geometry')
    task_ids=sorted(regions & row['positive']) if task_valid else []
    distances=row['query']['graph_distances']
    local_ids=sorted(i for i in confirmed if g.records[i]['kind']!='region' and any(distances.get(n,math.inf)<=radius for n in g.geometry_bindings[i]))
    links=region_links(g)
    def pack(indexes, valid=True):
        return {'ids':indexes,'valid':valid,
                'class':torch.tensor([ids.get(category(g.records[i]),1) for i in indexes],dtype=torch.long),
                'xyz':torch.tensor([g.records[i]['position'] for i in indexes],dtype=torch.float32).reshape(-1,3),
                'regions':torch.tensor([g.records[i]['kind']=='region' for i in indexes],dtype=torch.bool),
                'links':links,'region_class_ids':[i for i,v in enumerate(vocab) if v.startswith('region:')]}
    goal=row.get('goal_node'); goal_valid=goal is not None and goal in confirmed and g.records[goal]['kind']=='geometry'
    return {'global':pack(global_ids), 'task':pack(task_ids,task_valid), 'local':pack(local_ids), 'goal':pack([goal] if goal_valid else [],goal_valid)}


class SetDecoder(nn.Module):
    """Shared query decoder. Slots are trainable, not indexed by map node IDs."""
    def __init__(self, dim, classes, slots, heads=4, dropout=.0):
        super().__init__(); self.slots=dict(slots)
        self.queries=nn.ParameterDict({k:nn.Parameter(torch.randn(n,dim)*.02) for k,n in slots.items()})
        self.attn=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Linear(dim*2,dim),nn.LayerNorm(dim))
        self.cls=nn.Linear(dim,classes); self.xyz=nn.Linear(dim,3)
        self.link_q=nn.Linear(dim,dim,bias=False); self.link_k=nn.Linear(dim,dim,bias=False)
        self.relevance_class=nn.Embedding(classes,dim); self.relevance_xyz=nn.Linear(3,dim); self.relevance_head=nn.Linear(dim,1)

    def relevance(self,tokens,pad,queries):
        """Probe whether a specified class/position is relevant, not reconstruct its identity."""
        q=self.relevance_class(queries['class'])+self.relevance_xyz(queries['xyz']/20)
        h,_=self.attn(q[None],tokens[None],tokens[None],key_padding_mask=pad[None] if pad is not None else None,need_weights=False)
        return self.relevance_head(self.ff(self.norm(q+h[0]))).squeeze(-1)

    def forward(self,tokens,pad=None):
        out={}
        for name,q in self.queries.items():
            q=q[None].expand(len(tokens),-1,-1)
            z,_=self.attn(q,tokens,tokens,key_padding_mask=pad,need_weights=False)
            h=self.ff(self.norm(q+z))
            out[name]={'logits':self.cls(h),'xyz':self.xyz(h)*20}
            if name=='global': out[name]['links']=self.link_q(h)@self.link_k(h).transpose(-1,-2)/h.shape[-1]**.5
        return out


def match(logits,xyz,target):
    if not len(target['ids']):
        return torch.empty(0,dtype=torch.long,device=xyz.device),torch.empty(0,dtype=torch.long,device=xyz.device)
    c=target['class'].to(xyz.device); p=target['xyz'].to(xyz.device)
    with torch.no_grad():
        # Coordinates are meters, robustly scaled; rectangular assignment reports overflow.
        cost=-logits.float().softmax(-1)[:,c]+torch.cdist(xyz.float(),p,p=1)/6
        a,b=linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(a,device=xyz.device),torch.as_tensor(b,device=xyz.device)


def set_loss(pred, target, *, radius=.75, teacher=None):
    logits,xyz=pred['logits'],pred['xyz']; zero=logits.sum()*0
    m={k:0 for k in ('targets','oov','overflow','predictions','matched_correct','link_tp','link_fp','link_fn','link_pairs','e2e_link_tp','e2e_link_fp','e2e_link_fn','valid_sets')}
    m['coordinate_abs_m']=0.; m['coordinate_count']=0
    if not target['valid']: return zero, m
    a,b=match(logits,xyz,target); c=target['class'].to(xyz.device); p=target['xyz'].to(xyz.device)
    label=torch.zeros(len(logits),dtype=torch.long,device=xyz.device); label[a]=c[b]
    # unknown vocabulary is a dedicated class; it never counts as exact reconstruction.
    weights=torch.ones(logits.shape[-1],device=xyz.device); weights[0]=.2
    loss=F.cross_entropy(logits,label,weight=weights)
    if len(a): loss=loss+F.smooth_l1_loss(xyz[a]/2,p[b]/2)
    m.update(valid_sets=1,targets=len(c),oov=int((c==1).sum()),overflow=max(0,len(c)-len(logits)),predictions=int((logits.argmax(-1)!=0).sum()))
    hit_mapping={}
    if len(a):
        m['coordinate_abs_m']=float((xyz[a]-p[b]).abs().sum().detach()); m['coordinate_count']=3*len(a)
        # Evaluation assignment is independent of training matching: maximize exact
        # class + radius hits, then count all unmatched predictions and targets.
        with torch.no_grad():
            predicted=logits.argmax(-1); valid=predicted!=0
            good=(predicted[:,None]==c[None,:]) & (c[None,:]>1) & (torch.cdist(xyz.float(),p)<=radius) & valid[:,None]
            # SciPy already needs this matrix on CPU. Avoid a separate device
            # synchronization for every assigned slot in large buildings.
            hits_cpu=good.cpu().numpy()
            ga,gb=linear_sum_assignment(-hits_cpu.astype('int32'))
            m['matched_correct']=int(hits_cpu[ga,gb].sum())
            hit_mapping={int(x):target['ids'][int(y)] for x,y in zip(ga,gb) if hits_cpu[x,y]}
    if 'links' in pred and len(a):
        r=target['regions'].to(xyz.device)[b]; ra=a[r]; rb=b[r]
        if len(ra)>1:
            idx=[target['ids'][i] for i in rb.tolist()]
            t=torch.tensor([[(x,y) in target['links'] for y in idx] for x in idx],device=xyz.device)
            mask=~torch.eye(len(ra),dtype=torch.bool,device=xyz.device)
            edge=pred['links'][ra[:,None],ra[None,:]][mask]; y=t[mask]
            # Balance positive/negative observed edges where present.
            per=F.binary_cross_entropy_with_logits(edge,y.float(),reduction='none')
            loss=loss+sum(per[v].mean() for v in (y,~y) if v.any())/sum(bool(v.any()) for v in (y,~y))
            pos=edge.detach()>0; m.update(link_tp=int((pos&y).sum()),link_fp=int((pos&~y).sum()),link_fn=int((~pos&y).sum()),link_pairs=len(y))
    if 'links' in pred and 'region_class_ids' in target:
        predicted_class=logits.detach().argmax(-1)
        region_classes=torch.as_tensor(target['region_class_ids'],device=xyz.device,dtype=torch.long)
        rr=torch.where(torch.isin(predicted_class,region_classes))[0].tolist()
        actual={target['ids'][i] for i,r in enumerate(target['regions']) if bool(r)}
        actual_edges={(x,y) for x,y in target['links'] if x in actual and y in actual}
        hits=set(); fp=0
        predicted_links=(pred['links'].detach()>0).cpu().numpy()
        for a_idx,b_idx in zip(*predicted_links[rr][:,rr].nonzero()):
            x,y=rr[a_idx],rr[b_idx]
            if x==y: continue
            pair=(hit_mapping.get(x),hit_mapping.get(y))
            if pair in actual_edges and pair not in hits: hits.add(pair)
            else: fp+=1
        m.update(e2e_link_tp=len(hits),e2e_link_fp=fp,e2e_link_fn=len(actual_edges)-len(hits))
    if teacher is not None and len(a):
        # Match teacher/student via the same reference entities, not arbitrary slot order.
        ta,tb=match(teacher['logits'],teacher['xyz'],target); by_target={int(t):int(s) for s,t in zip(ta,tb)}
        sids=[]; tids=[]
        for s,t in zip(a,b):
            if int(t) in by_target:
                ti=by_target[int(t)]
                if int(teacher['logits'][ti].argmax())==int(c[t]) and c[t]>1 and torch.linalg.vector_norm(teacher['xyz'][ti]-p[t])<=radius:
                    sids.append(int(s)); tids.append(ti)
        if sids:
            loss=loss+.25*F.kl_div(F.log_softmax(logits[sids]/2,-1),F.softmax(teacher['logits'][tids].detach()/2,-1),reduction='batchmean')*4
            loss=loss+.1*F.smooth_l1_loss(xyz[sids]/2,teacher['xyz'][tids].detach()/2)
    return loss,m


def at(pred,i): return {k:v[i] for k,v in pred.items()}


def objective(pred,targets,teacher=None):
    losses={}; metrics={}
    for name in BRANCHES:
        ls=[]; ms=[]
        for i,t in enumerate(targets):
            if not t[name]['valid']: continue
            l,m=set_loss(at(pred[name],i),t[name],teacher=at(teacher[name],i) if teacher is not None else None)
            ls.append(l); ms.append(m)
        losses[name]=torch.stack(ls).mean() if ls else pred[name]['logits'].sum()*0
        metrics[name]={k:sum(m[k] for m in ms) for k in ms[0]} if ms else {}
    # Higher weight on task-conditioned reconstruction, not arbitrary full-map details.
    return (losses['global']+2*losses['task']+losses['local']+2*losses['goal'])/6,metrics


def counterfactual_loss(pred,rows,targets,margin=.2):
    """Same graph/instruction, different known remaining regions. No fake labels."""
    losses=[]; pred=pred['task']
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            a,b=rows[i],rows[j]; t,u=targets[i]['task'],targets[j]['task']
            if a['graph'] is not b['graph'] or a['instruction']!=b['instruction'] or not(t['valid'] and u['valid']) or set(t['ids'])==set(u['ids']): continue
            # Exclude ambiguous repeated positions and insignificant changes.
            if math.dist(a['position'],b['position'])<.25: continue
            for x,y,v in ((i,j,t),(j,i,u)):
                own,_=set_loss(at(pred,x),v); swapped,_=set_loss(at(pred,y),v)
                losses.append(F.relu(margin+own-swapped))
    return (torch.stack(losses).mean() if losses else pred['logits'].sum()*0),len(losses)


def reviewed_relevance(decoder,tokens,pad,rows,vocab):
    """Only explicitly reviewed object/portal labels; unknown never become negatives."""
    classes={k:i for i,k in enumerate(vocab)}; losses=[]; metrics=dict(known=0,positives=0,negatives=0,tp=0,fp=0,fn=0,correct=0,oov=0)
    for i,row in enumerate(rows):
        g=row['graph']; indexes=[j for j in sorted(row.get('reviewed',())) if j in row['known'] and g.records[j]['kind'] in ('object','portal') and eligible(g.records[j])]
        if not indexes: continue
        ids=torch.tensor([classes.get(category(g.records[j]),1) for j in indexes],device=tokens.device)
        metrics['oov']+=int((ids==1).sum()); keep=ids!=1
        if not keep.any(): continue
        p=torch.tensor([g.records[j]['position'] for j in indexes],device=tokens.device,dtype=tokens.dtype)
        y=torch.tensor([j in row['positive'] for j in indexes],device=tokens.device)[keep]
        pred=decoder.relevance(tokens[i],pad[i] if pad is not None else None,{'class':ids[keep],'xyz':p[keep]})
        losses.append(F.binary_cross_entropy_with_logits(pred,y.float())); z=pred.detach()>0
        metrics['known']+=len(y); metrics['positives']+=int(y.sum()); metrics['negatives']+=int((~y).sum()); metrics['tp']+=int((z&y).sum()); metrics['fp']+=int((z&~y).sum()); metrics['fn']+=int((~z&y).sum()); metrics['correct']+=int((z==y).sum())
    return torch.stack(losses).mean() if losses else tokens.sum()*0,metrics
