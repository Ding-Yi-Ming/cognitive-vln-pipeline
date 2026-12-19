"""GPT-first global semantic regions and optional containment hierarchy.

A physical connected component is a review scope only. All final semantic leaf
boundaries come from observed GPT seed assignments and verified geodesic links.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from ..io import file_digest, write_json, relpath
from ..mapping.geometry import Floor, graph_distances
from ..mapping.teacher_mapping import MappingTeacher
from ..pipeline.teacher import TeacherError
from PIL import Image, ImageDraw
from .review import save_jpeg
from .review_cache import review_settings
from .annotation import (GLOBAL_REGION_PROTOCOL, geometry_review_scopes,
                         region_components, audit_region_connectivity)
from .map import Observations, rebuild_semantics
from .region_refine import partition, prepare, connected, _geodesic_groups
from .semantic_atoms import GENERIC, REGION_NAMING_PROTOCOL, region_fields

PROMPT = """Create a reusable hierarchical indoor semantic region map for a small
navigation model. The colored map shows only physical connected components of
observed traversable geometry, NOT rooms or pre-existing semantic borders.
You are responsible for discovering the semantic regions across each entire
component using the supplied actual images, observation positions, and nodes.
Never use official room labels, evaluation instructions, goal or reference paths.
Do not infer room boundaries from clearance or force a fixed number of regions.

For each scope identify the distinct rooms and meaningful functional areas
that a language navigation instruction may refer to. Separate open-plan dining
and kitchen areas if the observed functions are genuinely distinct. Separate
different physical rooms even if they have exactly the same category.

Prefer natural ordinary rooms and substantial functional regions. Do NOT over-segment.
An ordinary bedroom is ONE bedroom, even if it contains a bed, chairs, wardrobe or
different furniture arrangements. A bathroom is normally ONE bathroom. A single
bed, vanity, sofa, table, corner, aisle beside furniture or viewpoint is NOT a region.
Only subdivide when there are genuinely distinct, substantial, independently
navigable zones that a person would naturally identify as separate places.
Optional hierarchy is useful for a bedroom suite that genuinely contains a main
bedroom, bathroom and balcony, each with sufficient observed navigable space
(balcony only when safely accessible), or a large open-plan space containing
substantial distinct functional areas, NOT
for assigning a region to every activity or item of furniture. These are examples,
not a fixed taxonomy. A parent must actually contain its children; mere adjacency
is NOT containment. Avoid artificial parents; flat regions are preferred otherwise.
Every optional child must have enough space for several existing navigation nodes:
at least four geometry nodes and 1.5 square metres of verified traversable floor.
The program will reject overly fine subdivisions. Do not force real small independent
rooms into other rooms merely because they are small; keep them as ordinary top-level
regions (at least two existing nodes when the physical scope allows it).
All children together cover their parent; use a natural flat leaf where subdivision
is not justified. Never use a mixed-functional-area placeholder.

For every leaf provide one or preferably several cited views taken FROM INSIDE
that leaf, at distinct actual observation stations. The same station must not be
claimed by different leaves, even when cameras look in different directions.
A view looking through a doorway is not evidence that the camera is in the room
beyond. Spatially distribute seeds throughout each actual region. A parent also
cites views from inside its descendant regions. The program assigns all observed
traversable cells to competing leaf seeds by shortest verified geodesic distance.
It separately completes the known physical room footprint, including occupied
furniture surfaces and non-traversable cells, without making them navigable, and
checks that each leaf and each parent union are internally connected. It will
reject wrong or conflicting seeds and ask for corrections. No polygons, invented
coordinates, synthetic node IDs or invented doors. Do not invent a region with
no inside observation. Use one short conventional functional category, precisely
the name shown to the small model; open vocabulary (e.g. bedroom, bathroom,
dining room, kitchen, office, hallway, sitting area). Keep appearance, size,
furniture, colors and other distinguishing attributes in a separate features
array (up to three facts); no modified names or compound room descriptions.
If an observed open-plan cooking zone or breakfast bar is too small or lacks
independent navigable seeds for its own region, preserve its actual functional
name (e.g. kitchen, breakfast bar) as a short feature of the containing leaf.
Do not infer such a zone from a single appliance or hallucinate a new room.
If function is genuinely uncertain use room/area/space with distinguishing
features and status uncertain. No unknown-purpose catch-all for distinct rooms.
Earlier GPT room cues are provisional hints only; verify with actual images.
Large black reconstruction holes or missing-depth views are not room features,
walls or entrances. Prefer actual visible evidence from other supplied views at
the same or nearby stations. Do not split a navigable room merely at a black gap,
invent features in it, or demand missing scene surfaces be reconstructed.
Return exactly the supplied JSON schema with a recursive tree of regions for
every represented scope. A leaf omits children or uses an empty children array.
A parent has category, features, status, evidence_refs and children in the same
recursive format. Do not change the physical geometry or object catalogue."""

# Conservative guards on optional subdivisions, not a fixed room taxonomy.
MIN_SUBREGION_NODES=4
MIN_SUBREGION_AREA_M2=1.5

SCHEMA={"scene":"exact scene ID","scopes":{"scope_id":{"regions":[
    {"category":"short functional category","features":[],"status":"confirmed or uncertain",
     "evidence_refs":["supplied frame:view"],"children":[]}]}}}


def scope_map(data,capture, *, camera_pose_evidence=False):
    """Rebuild review domains directly from physical geometry, ignoring old labels."""
    result=deepcopy(data);nodes=result["geometry"]["nodes"]
    floors=[Floor.load(r) for r in result["floor_maps"]]
    scopes=geometry_review_scopes(floors,nodes)
    if camera_pose_evidence:
        from .camera_region_binding import bind_camera_views
        rows=bind_camera_views(result["frames"],floors,scopes,nodes,root=capture)
        result["_camera_evidence"]=rows
        for ref,row in rows.items():
            if row["binding_status"]=="bound":
                scopes[row["camera_region"]]["evidence_refs"].append(ref)
    else:
        observer=Observations(result["frames"],capture,nodes,floors)
        for frame,record in result["frames"].items():
            n=observer.floor_anchor(frame,.95,allow_cell_path=True)
            if n:
                scopes[nodes[n]["regions"][0]]["evidence_refs"].extend(f"{frame}:{v}" for v,item in record["views"].items() if item.get("rgb_role")!="geometry_only")
    result["semantic"]["regions"]=scopes
    result["semantic"].pop("region_groups",None)
    return result


def select_global_views(data,index,cues,limit):
    """Prioritize actual room hints, spatial graph coverage and multiple angles."""
    nodes=data["geometry"]["nodes"];edges=data["geometry"]["edges"]
    by_station=defaultdict(list); by_frame=defaultdict(list)
    for ref,n in sorted(index.items()):
        by_station[n].append(ref);by_frame[ref.split(":",1)[0]].append(ref)
    chosen=[]; seen=set(); stations=set(); distance_cache={}; alternate=[]
    def add_station(n,preferred=None):
        if n in stations or len(chosen)>=limit:return
        if preferred is None:
            preferred=max(by_station[n],key=lambda ref:(len(by_frame[ref.split(":",1)[0]]),ref.endswith(":front"),ref))
        frame=preferred.split(":",1)[0]
        stations.add(n);chosen.append(preferred);seen.add(preferred)
        # Reserve additional directions at the same station for later, after
        # spatial coverage; several camera directions do not create extra seeds.
        alternate.extend(r for r in by_frame[frame] if r!=preferred and index[r]==n)
    scopes=data["semantic"]["regions"]
    for scope in scopes.values():
        candidates=[n for n in scope["nodes"] if n in by_station]
        if candidates:
            add_station(min(candidates,key=lambda n:(n not in scope["anchors"],n)))
    # Reserve at least two thirds of the image budget for distinct stations.
    station_budget=min(len(by_station),max(len(chosen),(2*limit+2)//3))
    for cue in cues:
        if len(chosen)>=max(len(scopes),station_budget//2):break
        if cue["ref"] in index:add_station(index[cue["ref"]],cue["ref"])
    def graph_cost(n):
        if n not in distance_cache: distance_cache[n]=graph_distances(nodes,edges,n)[0]
        return distance_cache[n]
    while len(chosen)<station_budget and set(by_station)-stations:
        pending=set(by_station)-stations
        n=max(pending,key=lambda v:(min((graph_cost(s).get(v,float("inf")) for s in stations),default=float("inf")),v))
        add_station(n)
    for ref in alternate:
        if len(chosen)>=limit:break
        if ref not in seen:chosen.append(ref);seen.add(ref)
    # Use any unused capacity for additional observation stations first.
    while len(chosen)<limit and set(by_station)-stations:
        pending=set(by_station)-stations
        n=max(pending,key=lambda v:(min((graph_cost(s).get(v,float("inf")) for s in stations),default=float("inf")),v))
        add_station(n)
    for ref in sorted(index):
        if len(chosen)>=limit:break
        if ref not in seen:chosen.append(ref);seen.add(ref)
    return chosen


def _fields(item,allowed,index):
    if not isinstance(item,dict) or set(item)-{"category","features","status","evidence_refs","children"}:
        raise ValueError("invalid semantic region fields")
    fields=region_fields(item["category"],item.get("features",[]))
    status=item["status"]
    if status not in {"confirmed","uncertain"} or (status=="uncertain" and fields["category"] not in GENERIC):
        raise ValueError("invalid region status")
    refs=item["evidence_refs"]
    if not isinstance(refs,list) or not refs or any(not isinstance(r,str) or r not in allowed or r not in index for r in refs):
        raise ValueError("region needs actual supplied inside observation refs")
    children=item.get("children",[])
    if not isinstance(children,list) or len(children)==1:
        raise ValueError("region children must be absent, empty or at least two")
    return {**fields,"status":status,"label_evidence":list(dict.fromkeys(refs)),
            "source":"gpt_global_semantic_seeds"},children


class RegionPatchError(ValueError):
    def __init__(self,message,refs=()):
        super().__init__(message)
        self.refs=list(refs)


def _seed_bridge(floor, owners, group, seeds, locked):
    """Reach another seed component via verified cells, never through a foreign seed."""
    from heapq import heappop, heappush
    start=min(seeds)
    component={start}
    stack=[start]
    while stack:
        for q,_ in floor.neighbors(stack.pop()):
            if q in group and q not in component:
                component.add(q)
                stack.append(q)
    targets=seeds-component
    queue=[]
    costs={}
    prev={}
    for cell in sorted(component & seeds):
        costs[cell]=0.
        heappush(queue,(0.,cell))
    while queue:
        d,p=heappop(queue)
        if d!=costs[p]:
            continue
        if p in targets:
            path=set()
            while p in prev:
                path.add(p)
                p=prev[p]
            return path
        for q,w in floor.neighbors(p):
            if q in owners and q not in locked and d+w<costs.get(q,float("inf")):
                costs[q]=d+w
                prev[q]=p
                heappush(queue,(d+w,q))
    raise ValueError("no verified path between camera seed components")


def _online_partition(floor,scope,seeds,nodes,edges):
    """Repair disconnected online evidence without changing camera refs or geometry."""
    pins=[set(s) for s in seeds]
    groups,owners=_geodesic_groups(floor,scope,pins,clearance_bias=0.)
    repairs=[]
    # A room observed on two sides of a competing seed can have disconnected
    # Voronoi cells. Each pass joins at least two components of its fixed pins.
    for i in range(len(seeds)):
        group=groups[i]
        while not connected(floor,group):
            path=_seed_bridge(floor,owners,group,pins[i],set().union(*pins)-pins[i])
            pins[i].update(path)
            groups,owners=_geodesic_groups(floor,scope,pins,clearance_bias=0.)
            group=groups[i]
            repairs.append({"leaf":i,"path_cells":sorted(path)})
    if any(not connected(floor,g) for g in groups):
        raise ValueError("seed repair disconnected a neighboring region")

    # Sparse navigation stations can straddle a boundary even when all dense
    # regions are connected. Try a single adjacent station as a boundary pin.
    cells={n:tuple(nodes[n]["cell"]) for n in scope["nodes"]}
    def components(mapping):
        members=[[] for _ in seeds]
        for n,p in cells.items():
            members[mapping[p]].append(n)
        return [len(region_components(nodes,edges,ns)) for ns in members]

    counts=components(owners)
    for i in range(len(seeds)):
        while counts[i]>1:
            locked=set().union(*pins)
            candidates=set()
            for n,p in cells.items():
                if owners[p]!=i:
                    continue
                for eid in nodes[n]["adjacent"]:
                    other=edges[eid]["to"]
                    if other in cells and cells[other] not in locked and owners[cells[other]]!=i:
                        candidates.add(other)
            best=None
            for n in sorted(candidates):
                trial=pins.copy()
                trial[i]=pins[i]|{cells[n]}
                parts,mapping=_geodesic_groups(floor,scope,trial,clearance_bias=0.)
                sizes=components(mapping)
                if sizes[i]>=counts[i] or any(not a or a>b for a,b in zip(sizes,counts)):
                    continue
                if not all(connected(floor,g) for g in parts):
                    continue
                score=(sum(sizes),sum(owners[p]!=v for p,v in mapping.items()),n)
                if best is None or score<best[0]:
                    best=score,trial,parts,mapping,sizes
            if best is None:
                raise ValueError("no connected navigation boundary adjustment")
            score,pins,groups,owners,counts=best
            repairs.append({"leaf":i,"boundary_node":score[2]})
    return groups,owners,repairs


def _partition_scope(sid,scope,patch,nodes,edges,floors,selected,index,*,stable_ids=None):
    """Validate one physical scope independently without mutating the map."""
    leaves={};groups={}
    if not isinstance(patch,dict) or set(patch)!={"regions"} or not isinstance(patch["regions"],list) or not patch["regions"]:
        raise ValueError("scope requires a nonempty semantic region tree")
    allowed=set(scope["evidence_refs"])&selected
    if not allowed: raise ValueError("represented scope has no supplied observation station")
    descriptors={}; leaf_ids=[]; group_ids=[]
    def visit(item,parent=None,depth=0):
        if depth>8:raise ValueError("region hierarchy exceeds supported depth")
        try:
            fields,children=_fields(item,allowed,index)
        except (ValueError,KeyError,TypeError) as error:
            refs=item.get("evidence_refs",[]) if isinstance(item,dict) else []
            raise RegionPatchError(str(error),[r for r in refs if isinstance(r,str)] if isinstance(refs,list) else []) from error
        generated=f"{sid}.{'g' if children else 'r'}{len(group_ids if children else leaf_ids)+1:03d}"
        rid=(stable_ids or {}).get(generated,generated)
        if rid in descriptors:raise ValueError("duplicate stable region ID")
        (group_ids if children else leaf_ids).append(rid)
        descriptors[rid]={**fields,"parent_region":parent,"scope":sid,"floor":scope["floor"]}
        if children:
            descriptors[rid]["children"]=[visit(c,rid,depth+1) for c in children]
        return rid
    for item in patch["regions"]:visit(item)
    station_sets=[{index[r] for r in descriptors[rid]["label_evidence"]} for rid in leaf_ids]
    camera_cells=getattr(index,"cell",None)
    if not camera_cells and sum(map(len,station_sets))!=len(set().union(*station_sets)):
        raise RegionPatchError("different semantic leaves claim the same observation station",
            [r for i,rid in enumerate(leaf_ids) if any(station_sets[i]&other for j,other in enumerate(station_sets) if i!=j) for r in descriptors[rid]["label_evidence"]])
    if any(n not in scope["nodes"] for stations in station_sets for n in stations):
        raise ValueError("semantic seed outside physical scope")
    floor=floors[scope["floor"]]
    # Pure verified geodesic Voronoi from GPT seeds. No clearance cores or
    # watershed hard boundaries, and no distance across blocked cells.
    seeds=([{camera_cells(r) for r in descriptors[rid]["label_evidence"]} for rid in leaf_ids]
           if camera_cells else [{tuple(nodes[n]["cell"]) for n in ss} for ss in station_sets])
    if camera_cells and sum(map(len,seeds))!=len(set().union(*seeds)):
        raise RegionPatchError("different semantic leaves claim the same measured camera cell",
                               [r for rid in leaf_ids for r in descriptors[rid]["label_evidence"]])
    repairs=[]
    if camera_cells and stable_ids and all(rid in stable_ids.values() for rid in leaf_ids):
        cell_groups,owners,repairs=_online_partition(floor,scope,seeds,nodes,edges)
    else:
        cell_groups,owners=partition(floor,scope,seeds,clearance_bias=0.)
    members=[[] for _ in leaf_ids]
    for n in scope["nodes"]:
        members[owners[tuple(nodes[n]["cell"])]].append(n)
    for i,rid in enumerate(leaf_ids):
        cells=cell_groups[i];ns=members[i]
        if camera_cells:
            # A sparse station can be shared by two cameras before partition;
            # rebind each camera to a station inside its actual leaf afterwards.
            from .camera_region_binding import safe_anchor
            stations={}
            for n in sorted(ns):
                stations.setdefault(tuple(nodes[n]["cell"]),n)
            rebound={safe_anchor(floor,cell,stations,cells,.95) for cell in seeds[i]}
            if None in rebound:
                raise RegionPatchError("camera seed lacks an in-leaf safe anchor",descriptors[rid]["label_evidence"])
            station_sets[i]=rebound
        if not ns or not station_sets[i]<=set(ns) or len(region_components(nodes,edges,ns))!=1:
            raise RegionPatchError("semantic leaf navigation subgraph disconnected or lacks seed",descriptors[rid]["label_evidence"])
        area=len(cells)*floor.cell**2
        if len(leaf_ids)>1 and len(ns)<2:
            raise RegionPatchError(f"region {rid} has only {len(ns)} geometry node; prefer natural larger regions",descriptors[rid]["label_evidence"])
        if descriptors[rid]["parent_region"] is not None and (len(ns)<MIN_SUBREGION_NODES or area+1e-9<MIN_SUBREGION_AREA_M2):
            raise RegionPatchError(f"optional subregion {rid} is too fine ({len(ns)} nodes, {area:.2f} m2); keep the natural larger room",descriptors[rid]["label_evidence"])
        refs=[r for r in scope["evidence_refs"] if r in index and
              (owners.get(camera_cells(r))==i if camera_cells else index[r] in ns)]
        lo=(min(p[0] for p in cells),min(p[1] for p in cells));hi=(max(p[0] for p in cells),max(p[1] for p in cells))
        leaves[rid]={**descriptors[rid],"nodes":ns,"cells":[list(c) for c in sorted(cells)],
                     "anchors":sorted(station_sets[i],key=lambda n:(-nodes[n]["clearance_m"],n))[:1],
                     "area_m2":round(len(cells)*floor.cell**2,3),
                     "observed_bounds_xz":[floor.xyz(lo)[::2],floor.xyz(hi)[::2]],
                     "evidence_refs":refs,"entities":[],"portals":[],
                     "boundary_status":"global_geodesic_from_semantic_seeds"}
    for repair in repairs:
        rid=leaf_ids[repair["leaf"]]
        leaves[rid]["boundary_status"]="verified_connectivity_repair"
        leaves[rid].setdefault("boundary_repairs",[]).append(repair)
    for gid in reversed(group_ids):
        descriptor=descriptors[gid]; children=descriptor["children"]
        descendant=[]
        for child in children:descendant.extend(groups[child]["leaf_regions"] if child in groups else [child])
        ns=sorted({n for rid in descendant for n in leaves[rid]["nodes"]})
        # Parent evidence must originate inside its descendants, not a distant view.
        descendant_cells={tuple(c) for rid in descendant for c in leaves[rid]["cells"]}
        if any((camera_cells(r) not in descendant_cells if camera_cells else index[r] not in ns)
               for r in descriptor["label_evidence"]):
            raise RegionPatchError("parent evidence station outside its descendants",descriptor["label_evidence"])
        if len(region_components(nodes,edges,ns))!=1:
            raise RegionPatchError("parent must be a connected union of descendant leaves",descriptor["label_evidence"])
        anchors={a for rid in descendant for a in leaves[rid]["anchors"]}
        groups[gid]={**descriptor,"leaf_regions":descendant,"nodes":ns,
                     "anchors":sorted(anchors,key=lambda n:(-nodes[n]["clearance_m"],n))[:1],
                     "area_m2":round(sum(leaves[r]["area_m2"] for r in descendant),3)}
    return leaves,groups


def apply_global_review(original,scoped,review,selected,index,*,stable_ids=None,unresolved_scopes=()):
    """Build exclusive semantic leaves and connected parent unions; no geometry changes."""
    if not isinstance(review,dict) or review.get("scene")!=original["source"]["scene"]:
        raise ValueError("global region review scene differs from map")
    scopes=scoped["semantic"]["regions"];patches=review.get("scopes")
    represented={rid for rid,s in scopes.items() if s["nodes"]}
    unresolved_scopes=set(unresolved_scopes)
    if not isinstance(patches,dict) or not unresolved_scopes<=represented or set(patches)!=represented-unresolved_scopes:
        raise ValueError("review exactly every represented physical scope except explicitly unresolved scopes")
    result=deepcopy(original);nodes=result["geometry"]["nodes"];edges=result["geometry"]["edges"]
    floors={f.id:f for f in (Floor.load(r) for r in result["floor_maps"])}
    leaves={};groups={};selected=set(selected)
    for sid,scope in sorted(scopes.items()):
        if not scope["nodes"] or sid in unresolved_scopes:
            # Preserve the measured physical domain without inventing a room
            # label or seed. It is a geometry-only unknown semantic scope.
            leaves[sid]={**deepcopy(scope),"parent_region":None,"scope":sid}
            if sid in unresolved_scopes:
                leaves[sid].update(status="geometry_only",semantic_status="unresolved",
                    boundary_status="unresolved_physical_scope",label_evidence=[])
                for n in scope["nodes"]:nodes[n]["regions"]=[sid]
            continue
        scoped_leaves,scoped_groups=_partition_scope(sid,scope,patches[sid],nodes,edges,floors,selected,index,stable_ids=stable_ids)
        if set(scoped_leaves)&set(leaves) or set(scoped_groups)&set(groups):raise ValueError("stable region ID repeated across scopes")
        leaves.update(scoped_leaves);groups.update(scoped_groups)
        for rid,leaf in scoped_leaves.items():
            for n in leaf["nodes"]:nodes[n]["regions"]=[rid]
    result["semantic"]["regions"]=leaves
    result["semantic"]["region_groups"]=groups
    # rebuild_semantics below binds objects to the newly partitioned cells by XYZ.
    entities=result["semantic"]["entities"]
    visual={k:v for k,v in original["semantic"]["relations"].items() if v.get("status")=="gpt_visual_relation" and
            v["subject"] in entities and v["object"] in entities}
    result["source"].update(region_partition_protocol=GLOBAL_REGION_PROTOCOL,
                            region_refinement_protocol=GLOBAL_REGION_PROTOCOL,
                            region_naming_protocol=REGION_NAMING_PROTOCOL)
    rebuild_semantics(result,list(floors.values()))
    result["semantic"]["relations"].update(visual)
    result["region_connectivity_audit"]=audit_region_connectivity(result)
    result["region_refinement"]={"protocol":GLOBAL_REGION_PROTOCOL,
        "before_regions":len(original["semantic"]["regions"]),"physical_scopes":len(scopes),
        "after_regions":len(leaves),"parent_regions":len(groups),
        "selected_view_count":len(selected),"discarded_old_semantic_boundaries":True,
        "unresolved_physical_scopes":sorted(unresolved_scopes),
        "optional_subregion_min_nodes":MIN_SUBREGION_NODES,"optional_subregion_min_area_m2":MIN_SUBREGION_AREA_M2}
    return result


REPAIR_PROMPT = PROMPT + """

REPAIR MODE: only revise the single scope in this request. Its previous tree and
validation error are supplied. Keep unrelated regions, seed assignments, and
hierarchy unchanged wherever possible. Previously shown IDs may remain as seeds;
use new seed IDs only from supplied views. The local graph positions and images
focus on the failed region and nearby stations, not the whole scene. Return only
this scope in the normal JSON schema. Never invent evidence or bypass validation.
"""


def _repair_request(scoped,capture,dest,context,index,sid,previous,error,focus,shown,limit,attempt):
    scope=scoped["semantic"]["regions"][sid]
    nodes=scoped["geometry"]["nodes"]
    allowed=set(scope["evidence_refs"])&index.keys()
    refs=[r for r in focus if r in allowed]
    # Prefer the implicated stations and additional nearby stations; when no
    # specific seeds are available, cover the failed scope rather than the scene.
    distances=[graph_distances(nodes,scoped["geometry"]["edges"],n)[0]
               for n in sorted({index[r] for r in refs})]
    def proximity(ref):
        return min((d.get(index[ref],float("inf")) for d in distances),default=0.)
    chosen=[];stations=set()
    def add(ref):
        if ref not in chosen and len(chosen)<limit:
            chosen.append(ref);stations.add(index[ref])
    for ref in refs[:max(1,limit//3)]:add(ref)
    for ref in sorted(allowed,key=lambda r:(proximity(r),r in shown,not r.endswith(":front"),r)):
        if len(chosen)>=limit:break
        if index[ref] not in stations:add(ref)
    for ref in sorted(allowed,key=lambda r:(proximity(r),r in shown,r)):
        if len(chosen)>=limit:break
        add(ref)
    images=[];actual=[]
    for offset in range(0,len(chosen),8):
        sheet=Image.new("RGB",(4*320,2*364),"#141820");draw=ImageDraw.Draw(sheet)
        for i,ref in enumerate(chosen[offset:offset+8]):
            f,v=ref.split(":",1);x,y=i%4*320,i//4*364
            try:
                with Image.open(relpath(capture,scoped["frames"][f]["views"][v]["rgb"])) as original:
                    img=original.convert("RGB");img.thumbnail((320,320))
                    sheet.paste(img,(x+(320-img.width)//2,y+(320-img.height)//2))
            except (OSError,ValueError,KeyError):
                continue
            actual.append(ref);draw.text((x+4,y+322),ref,fill="white")
            draw.text((x+4,y+340),index[ref],fill="white")
        if any(r in actual for r in chosen[offset:offset+8]):
            images.append(save_jpeg(sheet,dest/f"repair-{attempt:02d}-views-{offset//8:03d}.jpg"))
    permitted=allowed&(shown|set(actual))
    prior=context["scopes"].get(sid,{})
    request={"scene":context["scene"],"schema":SCHEMA,
        "scopes":{sid:{**{k:v for k,v in prior.items() if k!="views"},
            "views":{r:(index.context(r,nodes) if hasattr(index,"context") else
                        {"node":index[r],"position":nodes[index[r]]["position"]}) for r in sorted(permitted)}}},
        "previous_scope_tree":previous,"validation_error":error[:500],
        "focus_refs":refs,"selected_view_refs":actual,
        "previously_supplied_view_refs":sorted(allowed&shown),
        "image_manifest":[p.name for p in images]}
    return request,images,actual


from ..performance import timed

@timed("global_region_review")
def run_global_review(data,capture,traces,dest,cfg,*,initial_request=None,initial_response=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    scoped=(scope_map(data,capture,camera_pose_evidence=True) if cfg.get("camera_pose_evidence",False)
            else scope_map(data,capture))
    if "_camera_evidence" in scoped:
        write_json(dest/"region_evidence_audit.json",scoped["_camera_evidence"])
    context,images,index=prepare(scoped,capture,traces,dest,cfg.get("max_visual_review_views",72),
                                 selector=select_global_views)
    context["scopes"]=context.pop("regions")
    context["schema"]=SCHEMA
    context["map_legend"]="Review scopes are physical connected components, NOT semantic regions. Dark is blocked; gray unknown. Node IDs are observed station anchors."
    for sid,s in context["scopes"].items():
        s.pop("label",None)
        s["geometry_node_count"]=len(scoped["semantic"]["regions"][sid]["nodes"])
    scopes=scoped["semantic"]["regions"]
    represented={sid for sid,s in scopes.items() if s["nodes"]}
    if represented-set(context["scopes"]):
        raise ValueError("represented physical scope has no supplied evidence; cannot review")
    write_json(dest/"region_review_request.json",{"system":PROMPT,"input":context})
    teacher=MappingTeacher("gpt",review_settings(cfg,capture,region=True),dest)
    floors={f.id:f for f in (Floor.load(r) for r in scoped["floor_maps"])}
    nodes=scoped["geometry"]["nodes"];edges=scoped["geometry"]["edges"]
    shown=set(context["selected_view_refs"])
    valid={};failed={};previous={}
    audit={"initial_view_count":len(shown),"requests":[]}
    def review_request(prompt,request,files,expected,attempt):
        entry={"attempt":attempt,"scopes":sorted(expected),"view_count":len(request["selected_view_refs"]),"image_count":len(files)}
        audit["requests"].append(entry)
        try:
            raw=teacher.json_request(prompt,request,files)
            if attempt==1 and initial_response is not None:
                initial_response(raw,teacher,prompt,request,files)
            write_json(dest/f"raw-region-review-{attempt}.json",raw)
            patches=raw.get("scopes",{}) if isinstance(raw,dict) and raw.get("scene")==data["source"]["scene"] else {}
            if not isinstance(patches,dict):patches={}
            for sid in sorted(expected):
                patch=patches.get(sid)
                if patch is not None:previous[sid]=patch
                try:
                    _partition_scope(sid,scopes[sid],patch,nodes,edges,floors,shown,index)
                except (ValueError,KeyError,TypeError,IndexError) as error:
                    failed[sid]=(str(error),getattr(error,"refs",[]))
                else:
                    valid[sid]=patch;failed.pop(sid,None)
            if set(patches)==expected and not (expected-valid.keys()):
                if attempt!=1 or initial_response is None:
                    teacher.accept_review(prompt,request,files,raw)
            else:teacher.reject_review(prompt,request,files)
        except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
            for sid in expected-valid.keys():failed[sid]=(str(error),[])
        entry["accepted_scopes"]=sorted(expected&valid.keys())
        entry["errors"]={sid:failed[sid][0] for sid in expected if sid in failed}
        write_json(dest/"region_repair_audit.json",audit)
    if cfg["max_calls_total"]>0:
        first=(initial_request(scoped,context,images) if initial_request is not None else (PROMPT,context,images))
        review_request(*first,represented,1)
    for attempt in range(2,cfg["max_calls_total"]+1):
        if represented<=valid.keys():break
        # Round-robin across invalid scopes; accepted scopes are never re-sent.
        pending=sorted(represented-valid.keys(),key=lambda sid:(sum(sid in r["scopes"] for r in audit["requests"]),sid))
        sid=pending[0];error,focus=failed.get(sid,("missing region review",[]))
        request,files,refs=_repair_request(scoped,capture,dest,context,index,sid,previous.get(sid),error,focus,shown,
            max(1,min(24,cfg.get("max_visual_review_views",72))),attempt)
        shown.update(refs)
        write_json(dest/f"region-repair-request-{attempt}.json",{"system":REPAIR_PROMPT,"input":request})
        review_request(REPAIR_PROMPT,request,files,{sid},attempt)
    audit.update(accepted_scopes=sorted(valid),unresolved_scopes=sorted(represented-valid.keys()),
                 cache_hits=teacher.cache_hits,api_attempts=teacher.calls)
    write_json(dest/"region_repair_audit.json",audit)
    if represented-valid.keys():
        raise ValueError("global semantic region review failed for "+", ".join(sorted(represented-valid.keys()))+"; no fallback to watershed or invalid map")
    raw={"scene":data["source"]["scene"],"scopes":valid}
    result=apply_global_review(data,scoped,raw,shown,index)
    result["region_refinement"].update(review_requests=len(audit["requests"]),review_cache_hits=teacher.cache_hits,
        review_api_attempts=teacher.calls,local_repair_requests=max(0,len(audit["requests"])-1),
        review_images_total=sum(r["image_count"] for r in audit["requests"]))
    if "_camera_evidence" in scoped:
        from .camera_region_binding import bind_camera_views
        final_rows=bind_camera_views(result["frames"],list(floors.values()),
                                     result["semantic"]["regions"],result["geometry"]["nodes"],
                                     registry=scoped["_camera_evidence"])
        for rid,leaf in result["semantic"]["regions"].items():
            invalid=[ref for ref in leaf.get("label_evidence",[]) if
                     final_rows.get(ref,{}).get("camera_region")!=rid or
                     final_rows.get(ref,{}).get("binding_status")!="bound"]
            if invalid:
                write_json(dest/"region_evidence_audit.json",{"physical_scopes":scoped["_camera_evidence"],
                          "final_regions":final_rows,"invalid_seed_refs":invalid})
                raise RegionPatchError("final camera evidence contradicts leaf membership",invalid)
        write_json(dest/"region_evidence_audit.json",{"physical_scopes":scoped["_camera_evidence"],
                                                      "final_regions":final_rows})
    write_json(dest/"region_review.json",raw)
    result["source"]["region_review_sha256"]=file_digest(dest/"region_review.json")
    write_json(dest/"region_refinement.json",result["region_refinement"])
    write_json(dest/"region_connectivity_audit.json",result["region_connectivity_audit"])
    return result
