"""R2R-CE sample preparation, separated from frozen-map construction.

The repository's reference file is keyed by episode ID and uses `locations`.
Route-region supervision is a geometric proxy, not an entity visibility label.
"""
from __future__ import annotations
import gzip
import json
import math
from pathlib import Path
import torch
from .schema7 import load_schema7,tensorize,collate_maps,EDGE_TYPES,recorded_semantic_fact
from .query import PoseIndex,distances,pose_features,task_candidates


def read_json(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8') as f: return json.load(f)


def scene_id(value):
    return Path(value).stem


def load_manifest(path, *, official_proxy_holdout=False):
    """Explicit building-level partition, not a random episode split."""
    path=Path(path); data=read_json(path); seen=set(); result={}
    for split in ('train','val','test'):
        result[split]={}
        for row in data.get(split,[]):
            ident=scene_id(row['scene'])
            if ident in seen: raise ValueError(f'building reused across splits: {ident}')
            seen.add(ident)
            p=Path(row['map']); p=p if p.is_absolute() else path.parent/p
            payload=load_schema7(p)
            source=payload.get('source',{})
            if not source.get('scene') or scene_id(source['scene'])!=ident: raise ValueError(f'map scene mismatch: {ident}')
            if source.get('official_training_only') or source.get('uses_reference_geometry'):
                if not (source.get('official_training_only') is True and source.get('uses_reference_geometry') is True and source.get('dataset_split')=='train') or (split!='train' and not official_proxy_holdout):
                    raise ValueError('privileged reference map outside training; explicit train-only proxy holdout required')
            elif source.get('freeze_status') not in ('complete','partial'):
                raise ValueError('captured map must have explicit freeze status')
            result[split][ident]={'path':p,'graph':tensorize(payload)}
    if not result['train']: raise ValueError('no training buildings')
    return result


def heading_from_xyzw(q):
    x,y,z,w=map(float,q); norm=math.sqrt(x*x+y*y+z*z+w*w)
    if norm<=0: raise ValueError('invalid quaternion')
    x,y,z,w=(v/norm for v in (x,y,z,w))
    return math.atan2(-2*(x*z+w*y),1-2*(x*x+y*y))


class _RouteIndex(PoseIndex):
    def __init__(self, graph):
        from scipy.spatial import cKDTree
        super().__init__(graph)
        self.ids = [i for i in graph.adjacency if self.positioned[i]]
        self.tree = cKDTree(self.xyz[self.ids])
        self.regions = {i for i,r in enumerate(graph.records) if r['kind']=='region'
                        and recorded_semantic_fact(r) and graph.geometry_bindings[i]}

    def snap_route(self, route):
        # Use the spatial tree only to shortlist candidates. Resolve distance
        # and exact ties by (Euclidean distance, node index) as for live queries.
        near = self.tree.query_ball_point(route, 1. + 1e-12)
        result = []
        for point,neighbors in zip(route,near):
            nodes = (self.ids[j] for j in neighbors)
            d,i = min(((math.dist(point,self.graph.records[i]['position']),i) for i in nodes),
                      default=(math.inf,None))
            result.append((i,d) if d<=1. else (None,math.inf))
        return result


def generate_samples(buildings,annotation_path,reference_path,*,split='train',stride=5,labels_path=None):
    if split not in ('train','val','test') or stride<1: raise ValueError('invalid split or stride')
    episodes=read_json(annotation_path)['episodes']; refs=read_json(reference_path)
    external=read_json(labels_path) if labels_path else {}
    seen=set(); out=[]; audit={'missing_reference':0,'unsupported_pose':0,'unlinked_reference':0,'samples':0}
    # R2R repeats trajectories with different instructions. Share only read-only
    # geometry within this split, keyed by the exact scene, position and heading.
    poses={}; indexes={}; link_costs={}
    for episode in episodes:
        scene=scene_id(episode['scene_id']); eid=str(episode['episode_id'])
        if scene not in buildings: continue
        if (scene,eid) in seen: raise ValueError(f'duplicate episode {scene}/{eid}')
        seen.add((scene,eid)); graph=buildings[scene]['graph']
        if eid not in refs or not refs[eid].get('locations'):
            audit['missing_reference']+=1; continue
        points=refs[eid]['locations']; instruction=episode['instruction']['instruction_text']
        if not instruction.strip(): continue
        # Include the real start pose, then sampled genuine reference locations.
        start=episode['start_position']; heading=heading_from_xyzw(episode['start_rotation'])
        # Official train_gt already includes the start. Keep reference offsets
        # aligned, including subsequent revisits, and exclude the terminal pose.
        route=points if math.dist(start,points[0]) < 1e-6 else [start,*points]
        task=task_candidates(graph,instruction)
        if scene not in indexes:
            indexes[scene]=_RouteIndex(graph)
        index=indexes[scene]
        matches=index.snap_route(route)
        snapped=[i for i,_ in matches]
        for offset in range(0,max(1,len(route)-1),stride):
            p=route[offset]; g=snapped[offset]
            if g is None: audit['unsupported_pose']+=1; continue
            if offset==0: angle=heading
            else:
                a,b=route[offset-1],p
                angle=math.atan2(b[0]-a[0],-(b[2]-a[2])) if math.dist(a,b)>1e-5 else heading
            key=(scene,tuple(p),angle)
            if key not in poses:
                poses[key]=pose_features(graph,p,angle,index=index,snapped=matches[offset])
            query={**poses[key],**task}
            # No inference input below is modified using the reference trajectory.
            # Positives: explicit route-region proxy from valid, verified-reachable
            # remaining route samples. Off-route retained regions are negatives for
            # this narrow proxy, not assertions about task-language relevance.
            suffix=snapped[offset:]; linked=[]
            prev=g
            for j,nxt in enumerate(suffix):
                if nxt is None: break
                if nxt!=prev:
                    # Cache the directed cost only. The consistency threshold
                    # still depends on the current reference segment.
                    pair=(scene,prev,nxt)
                    if pair not in link_costs:
                        costs=query['graph_distances'] if prev==g else distances(graph,prev,target=nxt)
                        link_costs[pair]=costs.get(nxt,float('inf'))
                    cost=link_costs[pair]
                    # Reject obvious wall-crossing/incorrect snapping rather than
                    # treating any reachable pair as reference-adjacent.
                    segment=math.dist(route[offset+j-1],route[offset+j])
                    if cost>max(2.,segment*2+1.): break
                linked.append(nxt); prev=nxt
            if not linked or len(linked)<len(suffix): audit['unlinked_reference']+=1
            positive=set(); known=set()
            # Region negatives are valid only for a fully supported suffix.
            if len(linked)==len(suffix):
                for n in linked: positive.update(graph.memberships[n])
                known.update(index.regions)
                # Do not upgrade unknown region membership into positive truth.
                positive &= known
            label=external.get(scene,{}).get(eid,{}).get(str(offset),{})
            reviewed=set()
            # Explicit, independently reviewed per-pose labels only. Absence is unknown.
            for row in label.get('nodes',[]):
                if row.get('verified') is not True or not row.get('evidence_ref'): continue
                idx=graph.lookup.get((row['kind'],str(row['id'])))
                if idx is None: raise ValueError('reviewed label refers to absent node')
                known.add(idx); reviewed.add(idx)
                if row.get('relevant') is True: positive.add(idx)
                elif row.get('relevant') is False: positive.discard(idx)
                else: raise ValueError('reviewed relevance must be boolean')
            # A true waypoint target must be supported by the actual map geometry.
            # These are training targets only, never returned as model features.
            waypoint=next((n for n in linked[1:] if n!=g),None)
            out.append({'scene':scene,'episode_id':eid,'offset':offset,'split':split,
                        'instruction':instruction,'position':list(p),'heading':angle,'graph':graph,'query':query,
                        'positive':positive,'known':known,'waypoint':waypoint,
                        'goal_node':linked[-1] if linked and len(linked)==len(suffix) else None,'reviewed':reviewed,'label_source':'route_region_proxy+optional_reviewed'})
    audit['samples']=len(out)
    return out,audit


def collate_samples(rows, *, graph_targets=True):
    graphs=[r['graph'] for r in rows]; batch=collate_maps(graphs); b,n=batch['node_mask'].shape
    for name in ('global_node_mask','task_node_mask','local_node_mask'):
        mask=torch.zeros(b,n,dtype=torch.bool)
        for i,r in enumerate(rows): mask[i,:len(r['graph'].records)]=r['query'][name]
        batch[name]=mask
    batch['position_features']=torch.stack([r['query']['position_features'] for r in rows])
    relative=torch.zeros(b,n,10)
    for i,r in enumerate(rows): relative[i,:len(r['graph'].records)]=r['query']['relative_node_features']
    batch['relative_node_features']=relative
    positive=torch.zeros(b,n,dtype=torch.bool); known=torch.zeros_like(positive)
    for i,r in enumerate(rows):
        positive[i,list(r['positive'])]=True; known[i,list(r['known'])]=True
    # Supervise only geometry and explicit membership; unknown/semantic relations
    # are not trained as true. The graph head uses a subset masked from messages.
    e=batch['edge_type']; index=batch['edge_index']
    if not graph_targets:
        # Compression keeps the full message graph and has no held-edge loss.
        return batch,positive,known,index[:,:0],e[:0]
    verified=(e==EDGE_TYPES['geometry'])
    # Use only memberships of retained regions and portal crossings
    # with verified bindings. Other relationship targets remain unknown.
    for j,(a,c) in enumerate(index.T.tolist()):
        g=graphs[a//n]; ra,rc=g.records[a%n],g.records[c%n]
        if e[j]==EDGE_TYPES['membership']:
            region=ra if ra['kind']=='region' else rc if rc['kind']=='region' else None
            other=rc if region is ra else ra
            if region is not None and recorded_semantic_fact(region) and other['kind']=='geometry': verified[j]=True
        elif e[j] in (EDGE_TYPES['portal_region'],EDGE_TYPES['portal_geometry']):
            portal=ra if ra['kind']=='portal' else rc if rc['kind']=='portal' else None
            if portal is not None and portal['raw_record'].get('binding_status')=='verified_crossing': verified[j]=True
    pairs=index[:,verified]; labels=e[verified]
    return batch,positive,known,pairs,labels
