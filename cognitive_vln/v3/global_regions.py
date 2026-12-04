"""GPT-first global semantic regions and optional containment hierarchy.

A physical connected component is a review scope only. All final semantic leaf
boundaries come from observed GPT seed assignments and verified geodesic links.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from ..io import file_digest, write_json
from ..v2.geometry import Floor, graph_distances
from ..v2.teacher_mapping import MappingTeacher
from .annotation import (GLOBAL_REGION_PROTOCOL, geometry_review_scopes,
                         region_components, audit_region_connectivity)
from .map import Observations, rebuild_semantics
from .region_refine import partition, prepare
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
free cells to competing leaf seeds by shortest verified geodesic distance, and
checks that each leaf and each parent union are internally connected. It will
reject wrong or conflicting seeds and ask for corrections. No polygons, invented
coordinates, synthetic node IDs or invented doors. Do not invent a region with
no inside observation. Use one short conventional functional category, precisely
the name shown to the small model; open vocabulary (e.g. bedroom, bathroom,
dining room, kitchen, office, hallway, sitting area). Keep appearance, size,
furniture, colors and other distinguishing attributes in a separate features
array (up to three facts); no modified names or compound room descriptions.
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


def scope_map(data,capture):
    """Rebuild review domains directly from physical geometry, ignoring old labels."""
    result=deepcopy(data);nodes=result["geometry"]["nodes"]
    floors=[Floor.load(r) for r in result["floor_maps"]]
    scopes=geometry_review_scopes(floors,nodes)
    observer=Observations(result["frames"],capture,nodes,floors)
    for frame,record in result["frames"].items():
        n=observer.floor_anchor(frame,.95)
        if n:
            scopes[nodes[n]["regions"][0]]["evidence_refs"].extend(f"{frame}:{v}" for v in record["views"])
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


def apply_global_review(original,scoped,review,selected,index):
    """Build exclusive semantic leaves and connected parent unions; no geometry changes."""
    if not isinstance(review,dict) or review.get("scene")!=original["source"]["scene"]:
        raise ValueError("global region review scene differs from map")
    scopes=scoped["semantic"]["regions"];patches=review.get("scopes")
    represented={rid for rid,s in scopes.items() if s["nodes"]}
    if not isinstance(patches,dict) or set(patches)!=represented:
        raise ValueError("review exactly every represented physical scope")
    result=deepcopy(original);nodes=result["geometry"]["nodes"];edges=result["geometry"]["edges"]
    floors={f.id:f for f in (Floor.load(r) for r in result["floor_maps"])}
    leaves={};groups={};selected=set(selected)
    for sid,scope in sorted(scopes.items()):
        if not scope["nodes"]:
            # Preserve geometry-only cells with no navigable graph node.
            leaves[sid]={**deepcopy(scope),"parent_region":None,"scope":sid}
            continue
        patch=patches[sid]
        if not isinstance(patch,dict) or set(patch)!={"regions"} or not isinstance(patch["regions"],list) or not patch["regions"]:
            raise ValueError("scope requires a nonempty semantic region tree")
        allowed=set(scope["evidence_refs"])&selected
        if not allowed: raise ValueError("represented scope has no supplied observation station")
        descriptors={}; leaf_ids=[]; group_ids=[]
        def visit(item,parent=None,depth=0):
            if depth>8:raise ValueError("region hierarchy exceeds supported depth")
            fields,children=_fields(item,allowed,index)
            rid=f"{sid}.{'g' if children else 'r'}{len(group_ids if children else leaf_ids)+1:03d}"
            (group_ids if children else leaf_ids).append(rid)
            descriptors[rid]={**fields,"parent_region":parent,"scope":sid,"floor":scope["floor"]}
            if children:
                descriptors[rid]["children"]=[visit(c,rid,depth+1) for c in children]
            return rid
        for item in patch["regions"]:visit(item)
        station_sets=[{index[r] for r in descriptors[rid]["label_evidence"]} for rid in leaf_ids]
        if sum(map(len,station_sets))!=len(set().union(*station_sets)):
            raise ValueError("different semantic leaves claim the same observation station")
        if any(n not in scope["nodes"] for stations in station_sets for n in stations):
            raise ValueError("semantic seed outside physical scope")
        floor=floors[scope["floor"]]
        # Pure verified geodesic Voronoi from GPT seeds. No clearance cores or
        # watershed hard boundaries, and no distance across blocked cells.
        cell_groups,owners=partition(floor,scope,[{tuple(nodes[n]["cell"]) for n in ss} for ss in station_sets],
                                     clearance_bias=0.)
        members=[[] for _ in leaf_ids]
        for n in scope["nodes"]:
            members[owners[tuple(nodes[n]["cell"])]].append(n)
        for i,rid in enumerate(leaf_ids):
            cells=cell_groups[i];ns=members[i]
            if not ns or not station_sets[i]<=set(ns) or len(region_components(nodes,edges,ns))!=1:
                raise ValueError("semantic leaf navigation subgraph disconnected or lacks seed")
            area=len(cells)*floor.cell**2
            if len(leaf_ids)>1 and len(ns)<2:
                raise ValueError(f"region {rid} has only {len(ns)} geometry node; prefer natural larger regions")
            if descriptors[rid]["parent_region"] is not None and (len(ns)<MIN_SUBREGION_NODES or area+1e-9<MIN_SUBREGION_AREA_M2):
                raise ValueError(f"optional subregion {rid} is too fine ({len(ns)} nodes, {area:.2f} m2); keep the natural larger room")
            refs=[r for r in scope["evidence_refs"] if index.get(r) in ns]
            lo=(min(p[0] for p in cells),min(p[1] for p in cells));hi=(max(p[0] for p in cells),max(p[1] for p in cells))
            leaves[rid]={**descriptors[rid],"nodes":ns,"cells":[list(c) for c in sorted(cells)],
                         "anchors":sorted(station_sets[i],key=lambda n:(-nodes[n]["clearance_m"],n))[:1],
                         "area_m2":round(len(cells)*floor.cell**2,3),
                         "observed_bounds_xz":[floor.xyz(lo)[::2],floor.xyz(hi)[::2]],
                         "evidence_refs":refs,"entities":[],"portals":[],
                         "boundary_status":"global_geodesic_from_semantic_seeds"}
            for n in ns:nodes[n]["regions"]=[rid]
        for gid in reversed(group_ids):
            descriptor=descriptors[gid]; children=descriptor["children"]
            descendant=[]
            for child in children:descendant.extend(groups[child]["leaf_regions"] if child in groups else [child])
            ns=sorted({n for rid in descendant for n in leaves[rid]["nodes"]})
            # Parent evidence must originate inside its descendants, not a distant view.
            if any(index[r] not in ns for r in descriptor["label_evidence"]):
                raise ValueError("parent evidence station outside its descendants")
            anchors={a for rid in descendant for a in leaves[rid]["anchors"]}
            groups[gid]={**descriptor,"leaf_regions":descendant,"nodes":ns,
                         "anchors":sorted(anchors,key=lambda n:(-nodes[n]["clearance_m"],n))[:1],
                         "area_m2":round(sum(leaves[r]["area_m2"] for r in descendant),3)}
    result["semantic"]["regions"]=leaves
    result["semantic"]["region_groups"]=groups
    # Relink on actual approach/view support. Object coordinates, original views
    # and verified approaches remain unchanged.
    for obj in result["semantic"]["entities"].values():
        support=[t["node"] for t in obj["targets"]]+[v["node"] for v in obj["views"]]
        obj["region"]=next((nodes[n]["regions"][0] for n in support if n in nodes and nodes[n]["regions"]),None)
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
        "optional_subregion_min_nodes":MIN_SUBREGION_NODES,"optional_subregion_min_area_m2":MIN_SUBREGION_AREA_M2}
    return result


def run_global_review(data,capture,traces,dest,cfg):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    scoped=scope_map(data,capture)
    context,images,index=prepare(scoped,capture,traces,dest,cfg.get("max_visual_review_views",72),
                                 selector=select_global_views)
    context["scopes"]=context.pop("regions")
    context["schema"]=SCHEMA
    context["map_legend"]="Review scopes are physical connected components, NOT semantic regions. Dark is blocked; gray unknown. Node IDs are observed station anchors."
    for sid,s in context["scopes"].items():
        s.pop("label",None)
        s["geometry_node_count"]=len(scoped["semantic"]["regions"][sid]["nodes"])
    write_json(dest/"region_review_request.json",{"system":PROMPT,"input":context})
    teacher=MappingTeacher("gpt",cfg,dest)
    for attempt in range(cfg["max_calls_total"]):
        raw=teacher.json_request(PROMPT,context,images)
        write_json(dest/f"raw-region-review-{attempt+1}.json",raw)
        try:
            result=apply_global_review(data,scoped,raw,context["selected_view_refs"],index)
            break
        except (ValueError,KeyError,TypeError,IndexError) as error:
            context={**context,"correction_attempt":attempt+1,"validation_error":str(error)[:500]}
    else:
        raise ValueError("global semantic region review failed; no fallback to watershed or invalid map")
    write_json(dest/"region_review.json",raw)
    result["source"]["region_review_sha256"]=file_digest(dest/"region_review.json")
    write_json(dest/"region_refinement.json",result["region_refinement"])
    write_json(dest/"region_connectivity_audit.json",result["region_connectivity_audit"])
    return result
