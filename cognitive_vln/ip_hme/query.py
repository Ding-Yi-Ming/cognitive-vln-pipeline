"""Deterministic candidate generation and pose features; no reference-route inputs."""
from __future__ import annotations
import heapq
import math
import re
import torch


def words(value):
    return set(re.findall(r'[a-z0-9]+', str(value).lower()))


def node_text(record):
    raw=record['raw_record']
    # Never use building-specific IDs, reference path, or raw evidence filenames.
    items=[record['kind'],record['category'],record['label'],record['name'],*record['aliases']]
    if record['kind']=='portal': items.append(raw.get('description'))
    # Region/object semantic attributes are map facts, never provenance or ID features.
    features=raw.get('features') or []
    if isinstance(features,list): items.extend(x for x in features if isinstance(x,str))
    attrs=raw.get('attributes') or {}
    if isinstance(attrs,dict):
        items.extend(f'{k}: {v}' for k,v in sorted(attrs.items()) if isinstance(v,(str,bool,int,float)))
    return ' '.join(str(x) for x in items if isinstance(x,str) and x)


def distances(graph,start):
    if start not in graph.adjacency: raise ValueError('start is not a geometry node')
    dist={start:0.}; queue=[(0.,start)]
    while queue:
        d,i=heapq.heappop(queue)
        if d!=dist[i]: continue
        for j,c in graph.adjacency[i]:
            nd=d+c
            if nd<dist.get(j,float('inf')):
                dist[j]=nd; heapq.heappush(queue,(nd,j))
    return dist


def snap(graph,position,*,floor=None,max_distance=1.):
    p=tuple(float(v) for v in position)
    candidates=[(math.dist(p,graph.records[i]['position']),i) for i in graph.adjacency
                if graph.records[i]['position'] is not None and (floor is None or graph.records[i]['floor']==floor)]
    if not candidates: raise ValueError('no geometry position on requested floor')
    d,i=min(candidates)
    if d>max_distance: raise ValueError(f'pose outside supported map: {d:.3f}m')
    return i,d


def prepare_query(graph,instruction,position,heading,*,floor=None,local_radius=5.,task_budget=128,local_budget=128):
    return {**pose_features(graph,position,heading,floor=floor,local_radius=local_radius,local_budget=local_budget),
            **task_candidates(graph,instruction,task_budget=task_budget)}


def task_candidates(graph,instruction,*,task_budget=128):
    if task_budget<1: raise ValueError('invalid query budget')
    # Task candidates based only on lexical matches and their region hierarchy.
    # This is a conservative starter, not a pretrained semantic ranker.
    q=words(instruction); scores=[]
    for i,r in enumerate(graph.records):
        if r['kind'] not in ('object','region','portal'): continue
        # avoid matching generic type labels (e.g. "object")
        text=' '.join(str(v) for v in [r['category'],r['label'],r['name'],*r['aliases'],r['raw_record'].get('description')] if v)
        overlap=len(q&words(text))
        if overlap: scores.append((-overlap,i))
    seeds=[i for _,i in sorted(scores)[:task_budget]]
    task=set(seeds)
    for i in seeds:
        task.update(graph.memberships[i]); task.update(graph.geometry_bindings[i])
    # Retain matched seeds before truncating their associated geometry.
    selected=seeds+sorted(task-set(seeds)); selected=selected[:task_budget]
    task_mask=torch.zeros(len(graph.records),dtype=torch.bool); task_mask[selected]=True
    return {'task_node_mask':task_mask,'matched_task_nodes':seeds}


def pose_features(graph,position,heading,*,floor=None,local_radius=5.,local_budget=128):
    if local_budget<1 or local_radius<=0: raise ValueError('invalid query budget')
    start,error=snap(graph,position,floor=floor); d=distances(graph,start)
    current=graph.memberships[start]; rec=graph.records[start]; raw=rec['raw_record']
    n=len(graph.records)
    # 16-D: normalized xyz, heading sin/cos, snap error, clearance + validity,
    # floor/region availability, current degree, reachable fraction, distance stats,
    # same-floor reachable fraction, current-region fraction.
    same_floor=sum(graph.records[i]['floor']==rec['floor'] for i in d) if rec['floor'] is not None else 0
    region_count=sum(bool(graph.memberships[i]&current) for i in graph.adjacency)
    vals=[*(math.tanh(float(v)/20) for v in position),math.sin(heading),math.cos(heading),math.tanh(error),
          math.tanh(float(raw.get('clearance_m') or 0)/2),float(raw.get('clearance_m') is not None),
          float(rec['floor'] is not None),float(bool(current)),math.log1p(len(graph.adjacency[start]))/4,
          len(d)/len(graph.adjacency),math.tanh(sum(d.values())/len(d)/20),math.tanh(max(d.values())/50),
          same_floor/len(d),region_count/len(graph.adjacency)]
    assert len(vals)==16
    global_mask=torch.tensor([r['kind'] in ('region','portal','object') for r in graph.records])
    # Local candidates use only verified route distance and explicit bindings.
    # An approach binding gives proximity, not a claim of visibility.
    near=[]
    for i,bound in graph.geometry_bindings.items():
        distance=min((d[g] for g in bound if g in d),default=float('inf'))
        if distance<=local_radius: near.append((distance,i))
    local_mask=torch.zeros(n,dtype=torch.bool)
    local_mask[[i for _,i in sorted(near)[:local_budget]]]=True
    # Robot-frame geometry and directed graph distance. Coordinates are never
    # substituted for traversability. Each validity bit is explicit.
    relative_rows=[]
    for i,r in enumerate(graph.records):
        xyz=r['position']; features=[0.]*5
        if xyz is not None:
            dx,dy,dz=(xyz[j]-float(position[j]) for j in range(3))
            right=dx*math.cos(heading)+dz*math.sin(heading)
            forward=dx*math.sin(heading)-dz*math.cos(heading)
            features=[math.tanh(right/10),math.tanh(dy/5),math.tanh(forward/10),math.tanh(math.hypot(dx,dz)/10),1.]
        bound=graph.geometry_bindings[i]
        cost=min((d[g] for g in bound if g in d),default=float('inf'))
        relative_rows.append(features+[math.tanh(cost/20) if math.isfinite(cost) else 0.,float(math.isfinite(cost)),float(bool(bound)),float(bool(graph.memberships[i]&current)),float(r['floor'] is not None and r['floor']==rec['floor'])])
    relative=torch.tensor(relative_rows,dtype=torch.float32)
    return {'position_features':torch.tensor(vals,dtype=torch.float32),'relative_node_features':relative,'global_node_mask':global_mask,
            'local_node_mask':local_mask,'start_index':start,
            'snap_error_m':error,'graph_distances':d}


def trace(graph,output,*,batch_index=0,k=10):
    """Resolve importance back to real source records, not generated evidence."""
    scores=output['node_importance'][batch_index,:len(graph.records)].detach().cpu()
    order=torch.argsort(scores,descending=True)[:k].tolist()
    return [{'importance':float(scores[i]),**{k:v for k,v in graph.records[i].items() if k!='raw_record'}}
            for i in order]
