"""Room identity belongs to a measured area, never to a camera trajectory."""
from collections import Counter, defaultdict
from itertools import groupby
import numpy as np


def footprint(floor, cells):
    """Compact row runs in global grid coordinates, independent of viewport origin."""
    result=[]
    ox,oz=map(int,floor.origin)
    for x,row in groupby(sorted(cells),key=lambda c:c[0]):
        for _,run in groupby(enumerate(row),key=lambda p:p[1][1]-p[0]):
            zs=[int(p[1])+oz for _,p in run]
            result.append([int(x)+ox,zs[0],zs[-1]+1])
    return result


def match_areas(snapshot, floor, areas):
    """Match by overlap. Splits, merges and ambiguous correspondences need a new choice."""
    if not snapshot or snapshot["cell"]!=floor.cell:
        return {}
    ox,oz=map(int,floor.origin)
    forward=defaultdict(Counter)
    reverse=defaultdict(Counter)
    for i,old in enumerate(snapshot["parts"]):
        for x,start,stop in old["runs"]:
            for z in range(start,stop):
                j=areas.get((x-ox,z-oz))
                if j is not None:
                    forward[i][j]+=1
                    reverse[j][i]+=1
    result={}
    for i,counts in forward.items():
        j,n=counts.most_common(1)[0]
        if 2*n<=sum(counts.values()) or 2*n<=sum(reverse[j].values()):
            continue
        # A small boundary shift exchanges cells between two surviving areas.
        # A child with no other parent or a swallowed parent is a topology change.
        if any(k!=j and len(reverse[k])==1 for k in counts):
            continue
        if any(k!=i and len(forward[k])==1 for k in reverse[j]):
            continue
        rid=snapshot["parts"][i]["region_id"]
        if rid:
            result[j]=rid
    return result


def bind_areas(joint,state,request,floor,cuts):
    from ..mapping.semantic_cuts import components
    from .candidate_resolver import region_identity
    from .identity_merge import merge_plan
    choices=joint.area_assignments
    saved=state.get("area_bindings",{})
    if not choices and not saved:
        return None
    if choices and (floor is None or request.get("map_selection",{}).get("layer")!=floor.id):
        raise ValueError("area_assignments need the displayed map")
    redirects=merge_plan(state,[m.model_dump() for m in joint.identity_merges])
    bindings=dict(saved)
    if redirects:
        from copy import deepcopy
        bindings=deepcopy(bindings)
        for snap in bindings.values():
            for part in snap["parts"]:
                rid=part["region_id"]
                part["region_id"]=redirects.get(rid,rid)
    if floor is not None:
        layer=str(floor.id)
        if choices or (layer in bindings and cuts is not None):
            cells=set(map(tuple,np.argwhere(floor.nav)))
            parts,_=components(floor,cells,state.get("semantic_cuts",{}))
            owners={c:i for i,g in enumerate(parts) for c in g}
            assigned=match_areas(bindings.get(layer),floor,owners)
            seen=set()
            proposals=[joint.scene_understanding,*joint.region_updates]
            for choice in choices:
                i=choice.area_id
                if i>=len(parts) or i in seen or i not in {r["area"] for r in request.get("room_labels",{}).values()}:
                    raise ValueError("use a displayed area number once")
                seen.add(i)
                rid=choice.region_id
                if choice.region_proposal_index is not None:
                    n=choice.region_proposal_index
                    item=proposals[n] if n<len(proposals) else None
                    if item is None or item.status=="uncertain" or item.region_action=="uncertain":
                        raise ValueError("assignment needs a resolved room proposal")
                    rid=region_identity(state,f"{request['task']}:{request['seq']}",item.model_dump(),n)
                elif rid and rid not in state["working_regions"]:
                    raise ValueError("unknown room identity")
                assigned[i]=redirects.get(rid,rid)
            snapshot=dict(cell=float(floor.cell),parts=[
                dict(runs=footprint(floor,g),region_id=assigned.get(i)) for i,g in enumerate(parts)])
            if cuts is not None:
                new,_=components(floor,cells,cuts)
                if new!=parts:
                    mapped=match_areas(snapshot,floor,{c:i for i,g in enumerate(new) for c in g})
                    if any(assigned[i] and assigned[i] not in mapped.values() for i in seen):
                        raise ValueError("assign split or merged areas on the refreshed map, not the old one")
                    snapshot["parts"]=[dict(runs=footprint(floor,g),region_id=mapped.get(i))
                                       for i,g in enumerate(new)]
            bindings[layer]=snapshot
    counts=Counter(p["region_id"] for snap in bindings.values() for p in snap["parts"] if p["region_id"])
    if any(n>1 for n in counts.values()):
        raise ValueError("one area per room; clear the old assignment in the same action")
    return bindings if bindings!=saved else None
