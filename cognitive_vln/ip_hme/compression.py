"""Structured, bottleneck-only decoding for independent map pretraining.

The decoder takes only tokens and their padding mask. Matching and all map
identities stay on the supervision side. Sets describe recorded map facts,
not unobserved physical truth. Task set is the supported remaining region proxy.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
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


class TargetIndex:
    """Read-only CPU map facts scoped to a frozen graph and a training vocabulary."""
    def __init__(self, graph, vocab):
        self.graph = graph
        self.vocab = vocab
        self.class_ids = {s:i for i,s in enumerate(vocab)}
        self.region_classes = [i for i,v in enumerate(vocab) if v.startswith('region:')]
        self.links = region_links(graph)
        self.confirmed = {i for i,r in enumerate(graph.records) if eligible(r)}
        self.regions = {i for i in self.confirmed if graph.records[i]['kind']=='region'}
        self.local_candidates = sorted(self.confirmed - self.regions)
        self.global_set = self.pack(sorted(i for i in self.confirmed
                                           if graph.records[i]['kind']!='geometry'))
        self.neighborhoods = {}

    def pack(self, indexes, valid=True):
        records = self.graph.records
        return {'ids':indexes,'valid':valid,
                'class':torch.tensor([self.class_ids.get(category(records[i]),1) for i in indexes],dtype=torch.long),
                'xyz':torch.tensor([records[i]['position'] for i in indexes],dtype=torch.float32).reshape(-1,3),
                'regions':torch.tensor([records[i]['kind']=='region' for i in indexes],dtype=torch.bool),
                'links':self.links,'region_class_ids':self.region_classes}

    def local(self, query, radius):
        # Directed graph distances depend on the snapped node, not the
        # instruction or heading. Do not use the truncated reader mask here.
        key = (query.get('start_index'),radius)
        if key in self.neighborhoods:
            return self.neighborhoods[key]
        distances = query['graph_distances']
        bindings = self.graph.geometry_bindings
        ids = [i for i in self.local_candidates
               if any(distances.get(n,math.inf)<=radius for n in bindings[i])]
        result = self.pack(ids)
        if key[0] is not None:
            self.neighborhoods[key] = result
        return result


def target_sets(row, vocab, *, radius=5., cache=None):
    """Cache only map-derived facts. Route labels are specific to each row."""
    graph = row['graph']
    index = cache.get(id(graph)) if cache is not None else None
    if index is None or index.vocab is not vocab:
        index = TargetIndex(graph, vocab)
        if cache is not None:
            cache[id(graph)] = index
    valid = bool(index.regions) and index.regions.issubset(row['known'])
    task = sorted(index.regions & row['positive']) if valid else []
    goal = row.get('goal_node')
    supported = goal in index.confirmed and graph.records[goal]['kind']=='geometry'
    return {'global':index.global_set, 'task':index.pack(task,valid),
            'local':index.local(row['query'],radius),
            'goal':index.pack([goal] if supported else [],supported)}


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


_METRIC_NAMES = ('targets','oov','overflow','predictions','matched_correct',
                 'link_tp','link_fp','link_fn','link_pairs','e2e_link_tp',
                 'e2e_link_fp','e2e_link_fn','valid_sets','coordinate_count', 'coordinate_abs_m')


# SciPy releases the GIL in the solver. Keep the pool bounded on shared hosts
# and avoid thread dispatch for small local, task and counterfactual sets.
_MATCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix='ip-hme-match')


def _assigned_loss(pred, targets, radius=.75, teacher=None, *, metrics=True):
    """Batched costs, exact rectangular assignments and per-example reductions.

    As in DETR's HungarianMatcher, transfer costs together, then solve on CPU.
    Here each row has its own targets. Padding is excluded before assignment.
    """
    logits, xyz = pred['logits'], pred['xyz']
    batch, slots, classes = logits.shape
    device = logits.device
    sizes = [len(t['ids']) for t in targets]
    width = max(1, max(sizes))
    labels = torch.zeros(batch, width, dtype=torch.long)
    points = torch.zeros(batch, width, 3)
    for i, t in enumerate(targets):
        labels[i, :sizes[i]] = t['class']
        points[i, :sizes[i]] = t['xyz']
    c, p = labels.to(device), points.to(device)

    def assign(output):
        with torch.no_grad():
            prob = output['logits'].float().softmax(-1)
            cost = torch.cdist(output['xyz'].float(), p, p=1) / 6
            cost -= prob.gather(2, c[:, None].expand(-1, prob.shape[1], -1))
            matrices = cost.cpu().numpy()
        rows = [m[:, :n] for m,n in zip(matrices, sizes)]
        if batch > 1 and min(matrices.shape[1:]) >= 64:
            return list(_MATCH_POOL.map(linear_sum_assignment, rows))
        return [linear_sum_assignment(m) for m in rows]

    matches = assign(pred)
    # The empty class has weight 0.2. Loss is averaged per example before
    # averaging the branch, even with different assignment sizes or overflow.
    slot_labels = np.zeros((batch, slots), dtype=np.int64)
    slot_points = np.zeros((batch, slots, 3), dtype=np.float32)
    matched = np.zeros((batch, slots), dtype=bool)
    for i, (a,b) in enumerate(matches):
        slot_labels[i,a] = labels[i].numpy()[b]
        slot_points[i,a] = points[i].numpy()[b]
        matched[i,a] = True
    y = torch.from_numpy(slot_labels).to(device)
    weights = logits.new_ones(classes)
    weights[0] = .2
    ce = F.cross_entropy(logits.flatten(0,1), y.flatten(), weight=weights, reduction='none')
    loss = ce.view(batch, slots).sum(1) / weights[y].sum(1)
    delta = xyz - torch.from_numpy(slot_points).to(device)
    active = torch.from_numpy(matched).to(device)
    per = F.smooth_l1_loss(delta / 2, torch.zeros_like(delta), reduction='none')
    loss = loss + (per.sum(2)*active).sum(1) / (3*active.sum(1)).clamp_min(1)
    if not metrics:
        return loss, {}

    with torch.no_grad():
        predicted = logits.argmax(-1)
        good = (predicted[:,:,None] == c[:,None]) & (c[:,None] > 1)
        good &= torch.cdist(xyz.float(), p) <= radius
        hits = good.cpu().numpy()
        predictions = predicted.cpu().numpy()
        errors = (delta.abs().sum(2)*active).sum(1).tolist()
    total = dict.fromkeys(_METRIC_NAMES, 0)
    total.update(valid_sets=batch, targets=sum(sizes),
                 overflow=sum(max(0,n-slots) for n in sizes),
                 oov=int((labels==1).sum()), predictions=int((predictions!=0).sum()),
                 coordinate_abs_m=sum(errors), coordinate_count=3*int(matched.sum()))
    # Hit matching is independent of the training cost and includes OOV and
    # overflow in the denominator. Only global predictions have topology.
    have_links = 'links' in pred
    if have_links:
        predicted_links = (pred['links'].detach()>0).cpu().numpy()
        edge_indices, edge_labels, edge_weights = [], [], []
    for i, (t,(a,b),n) in enumerate(zip(targets, matches, sizes)):
        hit = hits[i,:,:n]
        mapping = {}
        if hit.any():
            ga,gb = linear_sum_assignment(-hit.astype('int32'))
            mapping = {int(x):t['ids'][int(j)] for x,j in zip(ga,gb) if hit[x,j]}
            total['matched_correct'] += len(mapping)
        if not have_links:
            continue
        region = t['regions'].cpu().numpy()
        idx = region[b]
        ra, rb = a[idx], b[idx]
        if len(ra)>1:
            ids = [t['ids'][j] for j in rb]
            src,dst = np.where(~np.eye(len(ids),dtype=bool))
            links = np.array([(ids[x],ids[y]) in t['links'] for x,y in zip(src,dst)])
            pos = predicted_links[i,ra[src],ra[dst]]
            total['link_tp'] += int((pos & links).sum())
            total['link_fp'] += int((pos & ~links).sum())
            total['link_fn'] += int((~pos & links).sum())
            total['link_pairs'] += len(links)
            # Independently balance positive/negative edges for this row.
            counts = np.bincount(links.astype(np.int64), minlength=2)
            weight = 1. / (np.count_nonzero(counts) * counts[links.astype(np.int64)])
            edge_indices.append((i*slots + ra[src])*slots + ra[dst])
            edge_labels.append(links)
            edge_weights.append(weight)
        if 'region_class_ids' in t:
            rr = np.flatnonzero(np.isin(predictions[i], t['region_class_ids']))
            actual = {t['ids'][j] for j in np.flatnonzero(region)}
            actual_edges = {(x,y) for x,y in t['links'] if x in actual and y in actual}
            src,dst = np.nonzero(predicted_links[i][np.ix_(rr,rr)])
            pairs = [(mapping.get(rr[x]),mapping.get(rr[y])) for x,y in zip(src,dst) if x!=y]
            tp = len(actual_edges.intersection(pairs))
            total['e2e_link_tp'] += tp
            total['e2e_link_fp'] += len(pairs)-tp
            total['e2e_link_fn'] += len(actual_edges)-tp
    if have_links and edge_indices:
        index = torch.from_numpy(np.concatenate(edge_indices)).to(device)
        edge = pred['links'].flatten()[index]
        truth = torch.from_numpy(np.concatenate(edge_labels)).to(edge)
        weight = torch.from_numpy(np.concatenate(edge_weights)).to(edge)
        binary = F.binary_cross_entropy_with_logits(edge, truth, reduction='none')
        loss = loss.index_add(0, index//(slots*slots), binary*weight)
    if teacher is not None:
        # A teacher only contributes at matched, correct, in-tolerance slots.
        tclass = teacher['logits'].detach().argmax(-1).cpu().numpy()
        tpos = teacher['xyz'].detach().cpu()
        extras = []
        for i, ((a,b),(ta,tb)) in enumerate(zip(matches, assign(teacher))):
            by_target = dict(zip(tb,ta))
            selected = [(s,by_target[j]) for s,j in zip(a,b) if j in by_target
                        and labels[i,j]>1 and tclass[i,by_target[j]]==labels[i,j]
                        and torch.linalg.vector_norm(tpos[i,by_target[j]]-points[i,j])<=radius]
            if not selected:
                extras.append(loss.new_zeros(()))
                continue
            student_ids, teacher_ids = map(list, zip(*selected))
            extras.append(F.kl_div(F.log_softmax(logits[i,student_ids]/2,-1),
                                   F.softmax(teacher['logits'][i,teacher_ids].detach()/2,-1),reduction='batchmean')
                          + .1*F.smooth_l1_loss(xyz[i,student_ids]/2, teacher['xyz'][i,teacher_ids].detach()/2))
        loss = loss + torch.stack(extras)
    return loss, total


def set_loss(pred, target, *, radius=.75, teacher=None):
    def single(row):
        return {k:v.unsqueeze(0) for k,v in row.items()}
    if not target['valid']:
        return pred['logits'].sum()*0, dict.fromkeys(_METRIC_NAMES, 0)
    loss,metrics = _assigned_loss(single(pred), [target], radius, single(teacher) if teacher else None)
    return loss[0], metrics


def objective(pred,targets,teacher=None):
    losses={}; metrics={}
    for name in BRANCHES:
        keep = [i for i,t in enumerate(targets) if t[name]['valid']]
        if not keep:
            losses[name] = pred[name]['logits'].sum()*0
            metrics[name] = {}
            continue
        def take(output):
            if len(keep)==len(targets):
                return output[name]
            return {k:v[keep] for k,v in output[name].items()}
        loss,metrics[name] = _assigned_loss(take(pred), [targets[i][name] for i in keep],
                                            teacher=take(teacher) if teacher else None)
        losses[name] = loss.mean()
    return (losses['global']+2*losses['task']+losses['local']+2*losses['goal'])/6,metrics


def counterfactual_loss(pred,rows,targets,margin=.2):
    """Match each distinct (prediction, target row) once, retaining all pair weights."""
    task = pred['task']
    pairs = []
    assignments = {}
    def use(x,y):
        return assignments.setdefault((x,y),len(assignments))
    for i,a in enumerate(rows):
        t = targets[i]['task']
        if not t['valid']:
            continue
        for j in range(i+1,len(rows)):
            b=rows[j]; u=targets[j]['task']
            if (a['graph'] is not b['graph'] or a['instruction']!=b['instruction']
                    or not u['valid'] or set(t['ids'])==set(u['ids'])
                    or math.dist(a['position'],b['position'])<.25):
                continue
            for x,y in ((i,j),(j,i)):
                pairs.append((use(x,x),use(y,x)))
    if not pairs:
        return task['logits'].sum()*0,0
    which = [x for x,_ in assignments]
    per,_ = _assigned_loss({k:v[which] for k,v in task.items()},
                           [targets[y]['task'] for _,y in assignments],metrics=False)
    own,swapped = zip(*pairs)
    return F.relu(margin+per[list(own)]-per[list(swapped)]).mean(),len(pairs)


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
