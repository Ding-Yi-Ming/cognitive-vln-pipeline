"""Region-only semantic refinement of an immutable, GPT-reviewed sensor map."""
import argparse
from collections import defaultdict
from copy import deepcopy
from heapq import heappop, heappush
from math import dist
from pathlib import Path

from PIL import Image, ImageDraw

from ..io import file_digest, read_json, relpath, write_json
from ..mapping.geometry import Floor
from ..mapping.teacher_mapping import MappingTeacher
from ..mapping.build import read_traces
from .evaluate import validate_frozen_map
from .map import Observations, rebuild_semantics, summarize
from .review import map_image, save_jpeg
from .semantic_atoms import GENERIC, region_fields, REGION_NAMING_PROTOCOL
from .annotation import audit_region_connectivity, region_components

PROTOCOL = "evidence_anchored_atomic_regions_v2"
BOUNDARIES = {"doorway", "open_function_transition", "hallway_transition", "observed_spatial_separation"}
PROMPT = """Refine ONLY the spatial regions of a frozen indoor sensor map.
The map will be reused by a small on-device navigation model without GPT. Your objective
is compact, accurate atomic places that make future language-guided waypoint selection easy,
not detailed captions or more labels. A kitchen region already expresses its room identity:
do not encode its walls, floor materials, carpet, door or surrounding room as separate region
names. Use physical connections for structure and independent objects for landmarks.
Each distinct room/functional zone should have one short, meaningful category that you
choose freely from an open vocabulary based on actual views. The examples below are
illustrative and non-exhaustive, not a fixed taxonomy. Introduce other appropriate
categories whenever the evidence supports them; never force a region into an example
category. Preserve different physical rooms even when their category is identical.
The existing geometric basins are proposals, not room identities. Each atomic region is a
spatially coherent room or explicitly distinguishable functional area, not one object or
one camera viewpoint. Distinguish bedrooms, bathrooms, kitchens, dining areas, halls,
stairs/landings, etc. Do not combine different functions as a suite or generic room with
objects from unrelated spaces. Do not split the same room just because it has several
landmarks. Two separate rooms can have the same category. An open plan can contain real
distinct functional zones if the images and viewpoint positions support the separation.
Use only the actual supplied views and their camera-station nodes. A seed view must be
taken FROM INSIDE the proposed region, not merely show another room through a doorway.
Earlier mapping room cues are provisional; verify them against images. Never use task
instructions, official labels, reference paths, or hidden geometry.
For each parent with visual evidence, actively test whether it is too coarse. Compare
the supplied stations across its full spatial extent. If they show independent rooms
or meaningful functional zones, you MUST propose multiple parts, even if the original
parent label sounds plausible. A bedroom suite with a separate sleeping and bathroom
area, or an open kitchen with an identifiable dining area, are examples of cases to
inspect, NOT assumptions that every such space must split. Treat all distinct spaces
as separate places even if no door object was detected. A parent may have more than
two parts. Keep one part only if the evidence supports one coherent place or is
insufficient to establish a real boundary. Do not merely rename a heterogeneous basin. A catch-all name such as "mixed functional
area" or "mixed-use zone" is not a room category and must never substitute for subdivision.
For each parent propose one part (keep and relabel) or multiple parts (subdivide). For every part cite view refs from that parent, preferably multiple
spatially distinct stations. Separate parts must have distinct station nodes; never
assign different functions to the same station. For a split specify the observed
boundary kind and cite supporting views. The program extends seeds over the parent's
verified traversable cells only; it cannot add or remove geometry or move nodes, and
will retain the parent if a connected partition cannot be verified.
Use only the shortest conventional functional name for category (e.g. bedroom, living
room, bathroom, kitchen, hallway, home office). These are examples, not a whitelist.
Do not add appearance, size, color, material, decoration, furnishings, nearby rooms,
or a combination of different room functions to the name. Put up to three truly
distinguishing, observed facts in the separate features array. The program uses the
category alone as the display name. If uncertain use category room/area/space and
actual distinguishing features; NOT "room with sofa and television". Two distinct
places may share exactly the same category; their region IDs distinguish them.
Do not guess a room function.
If the boundary or distinction is uncertain, keep one part. Never change objects,
approach positions, physical edges or safety constraints. Output only structured JSON."""


def view_index(data, floors):
    """Bind each archived view to an existing, same-floor, physically reachable station."""
    if "_camera_evidence" in data:
        from .camera_region_binding import CameraViewIndex
        return CameraViewIndex(data["_camera_evidence"])
    observer = Observations(data["frames"], data["capture_root"], data["geometry"]["nodes"], floors)
    regions = data["semantic"]["regions"]
    by_frame = {}
    out = {}
    for rid, region in sorted(regions.items()):
        for ref in region["evidence_refs"]:
            frame, view = ref.split(":", 1)
            if frame not in data["frames"] or view not in data["frames"][frame]["views"]:
                continue
            if data["frames"][frame]["views"][view].get("rgb_role")=="geometry_only":
                continue
            allow_cell_path = region.get("source") == "physical_review_scope"
            key = (frame, allow_cell_path)
            if key not in by_frame:
                by_frame[key] = observer.floor_anchor(frame, .95, allow_cell_path=allow_cell_path)
            anchor = by_frame[key]
            if anchor in region["nodes"]:
                out[ref] = anchor
    return out


def select_views(data, index, cues=(), limit=72):
    """Prioritize distinct room cues, then spatial coverage rather than object counts."""
    nodes = data["geometry"]["nodes"]
    regions = data["semantic"]["regions"]
    candidates = {rid: sorted(set(r["evidence_refs"]) & index.keys()) for rid,r in regions.items()}
    chosen = []
    seen = set()
    def add(ref):
        if ref not in seen:
            chosen.append(ref); seen.add(ref)
    # Every observed basin gets a view even when the soft budget is smaller.
    for rid, refs in candidates.items():
        if refs:
            add(min(refs, key=lambda ref: (index[ref] not in regions[rid]["anchors"], ref)))
    for cue in cues:
        if cue["ref"] in index and len(chosen) < limit:
            add(cue["ref"])
    while len(chosen) < limit:
        progress = False
        for rid, refs in candidates.items():
            if len(chosen) >= limit:
                break
            stations = {index[ref] for ref in refs if ref in seen}
            remain = [ref for ref in refs if ref not in seen and index[ref] not in stations]
            if not remain:
                continue
            def score(ref):
                p = nodes[index[ref]]["position"]
                return min((dist(p, nodes[n]["position"]) for n in stations), default=0.)
            add(max(remain, key=lambda ref: (score(ref), ref)))
            progress = True
        if not progress:
            break
    # Additional angles at selected stations, if there is remaining budget.
    while len(chosen) < limit:
        progress = False
        for refs in candidates.values():
            if len(chosen) >= limit:
                break
            remain = [ref for ref in refs if ref not in seen]
            if remain:
                add(remain[0]); progress = True
        if not progress:
            break
    return chosen


def room_cues(data, traces, index):
    """Use earlier GPT room cues as review hints, not as proof or automatic labels."""
    refs_by_frame = defaultdict(list)
    for ref in index:
        refs_by_frame[ref.split(":",1)[0]].append(ref)
    cues = {}
    for t in traces:
        for d in t["decisions"]:
            choice = d.get("choice", {})
            refs = refs_by_frame.get(d.get("frame"))
            if not refs or not choice.get("room"):
                continue
            try:
                fields = region_fields(choice["room"], choice.get("room_features", []))
            except ValueError:
                continue
            ref = min(refs, key=lambda x: (not x.endswith(":front"), x))
            key = (index[ref], fields["category"], tuple(fields["features"]) if fields["category"] in GENERIC else ())
            cues.setdefault(key, {"ref": ref, "node": index[ref], **fields})
    return list(cues.values())


def validate_review(review, data, index, selected):
    """Validate reviewed view provenance without trusting GPT-generated coordinates."""
    if not isinstance(review, dict) or review.get("scene") != data["source"]["scene"]:
        raise ValueError("region review scene differs from map")
    patches = review.get("regions")
    regions = data["semantic"]["regions"]
    visible = {r for r, row in regions.items() if set(row["evidence_refs"]) & set(selected)}
    if not isinstance(patches, dict) or set(patches) != visible:
        raise ValueError("review exactly the parents with supplied views")
    for rid, patch in patches.items():
        allowed = set(regions[rid]["evidence_refs"]) & set(selected) & index.keys()
        if not isinstance(patch, dict) or set(patch)-{"parts", "boundary_kind", "boundary_evidence"}:
            raise ValueError("invalid regional review fields")
        def check_refs(refs):
            if not isinstance(refs, list) or not refs or not all(isinstance(v,str) and v in allowed for v in refs):
                raise ValueError("region evidence must be supplied, localized views of the parent")
        parts = patch.get("parts")
        if not isinstance(parts,list) or not parts:
            raise ValueError("region requires at least one atomic part")
        for part in parts:
            if not isinstance(part,dict) or set(part)-{"category","features","status","evidence_refs"}:
                raise ValueError("invalid atomic part fields")
            f = region_fields(part["category"],part.get("features",[]))
            if part.get("status") not in {"confirmed","uncertain"} or (
                    part["status"]=="uncertain" and f["category"] not in GENERIC):
                raise ValueError("invalid region label status")
            check_refs(part["evidence_refs"])
        if len(parts)>1:
            if patch.get("boundary_kind") not in BOUNDARIES:
                raise ValueError("split requires an observed spatial or functional boundary")
            check_refs(patch.get("boundary_evidence"))
    return review


def connected(floor, cells):
    if not cells:
        return False
    seen = {min(cells)}; pending = list(seen)
    while pending:
        for q,_ in floor.neighbors(pending.pop()):
            if q in cells and q not in seen:
                seen.add(q); pending.append(q)
    return seen == cells


def _geodesic_groups(floor, parent, seeds, *, clearance_bias):
    """Multi-source geodesic partition over verified parent cells, not Euclidean polygons."""
    cells = {tuple(c) for c in parent["cells"]}
    if not cells or any(not floor.contains(c) for c in cells):
        raise ValueError("parent has invalid traversable cells")
    owners = {}; costs = {}; queue = []
    for i, group in enumerate(seeds):
        for p in group:
            if p not in cells or p in owners:
                raise ValueError("split seeds overlap or leave parent")
            owners[p]=i; costs[p]=0.; heappush(queue,(0.,i,p))
    while queue:
        cost,i,p = heappop(queue)
        if (cost,i)!=(costs[p],owners[p]):
            continue
        for q,w in floor.neighbors(p):
            if q not in cells:
                continue
            # Narrow passages have greater geodesic cost: no edge or cell is removed.
            weight = w * (1. + clearance_bias / max(.10,float(floor.clearance[q])))
            new = cost + weight
            if (new,i)<(costs.get(q,float("inf")),owners.get(q,len(seeds))):
                costs[q]=new; owners[q]=i; heappush(queue,(new,i,q))
    groups = [{p for p,owner in owners.items() if owner==i} for i in range(len(seeds))]
    if set(owners)!=cells:
        raise ValueError("split cannot form connected parts covering parent")
    return groups,owners


def partition(floor, parent, seeds, *, clearance_bias=.10):
    groups,owners=_geodesic_groups(floor,parent,seeds,clearance_bias=clearance_bias)
    if any(not connected(floor,g) for g in groups):
        raise ValueError("split cannot form connected parts covering parent")
    return groups, owners


def _part_fields(part):
    return {**region_fields(part["category"],part.get("features",[])), "status":part["status"],
            "label_evidence":list(dict.fromkeys(part["evidence_refs"])),
            "source":"geometry_and_gpt_region_refinement"}


def split_region(rid, parent, patch, floor, nodes, index, edges=None):
    """Return children, without mutating input. Each seed station stays in its child."""
    parts = sorted(patch["parts"], key=lambda p: min(index[v] for v in p["evidence_refs"]))
    stations = [{index[v] for v in part["evidence_refs"]} for part in parts]
    if sum(map(len,stations)) != len(set().union(*stations)):
        raise ValueError("different parts claim the same observation station")
    if any(n not in parent["nodes"] or nodes[n]["floor"]!=parent["floor"] for group in stations for n in group):
        raise ValueError("seed station outside parent")
    groups, owners = partition(floor,parent,[{tuple(nodes[n]["cell"]) for n in group} for group in stations])
    child_ids = [f"{rid}.part_{i+1:02d}" for i in range(len(parts))]
    child_nodes = [[] for _ in parts]
    for n in parent["nodes"]:
        cell = tuple(nodes[n]["cell"])
        if cell not in owners:
            raise ValueError("parent node missing from partition cells")
        child_nodes[owners[cell]].append(n)
    if any(not stations[i]<=set(child_nodes[i]) for i in range(len(parts))):
        raise ValueError("part lost a verified seed anchor")
    result = {}
    for i,(cid,part,cells,members) in enumerate(zip(child_ids,parts,groups,child_nodes)):
        if not members:
            raise ValueError("part has no reachable geometry node")
        if edges is not None and len(region_components(nodes,edges,members))!=1:
            raise ValueError("child navigation graph is not internally connected")
        refs = [ref for ref in parent["evidence_refs"] if index.get(ref) in members]
        lo=(min(p[0] for p in cells),min(p[1] for p in cells))
        hi=(max(p[0] for p in cells),max(p[1] for p in cells))
        result[cid] = {**_part_fields(part), "parent_region":rid, "floor":parent["floor"],
            "nodes":members,"anchors":sorted(stations[i],key=lambda n:(-nodes[n]["clearance_m"],n))[:1],
            "cells":[list(c) for c in sorted(cells)],"area_m2":round(len(cells)*floor.cell**2,3),
            "observed_bounds_xz":[floor.xyz(lo)[::2],floor.xyz(hi)[::2]],"evidence_refs":refs,
            "entities":[],"portals":[],"boundary_status":"geodesic_partition_from_observed_seeds",
            "boundary_kind":patch["boundary_kind"],"boundary_evidence":patch["boundary_evidence"]}
    return result


def refine_regions(data, review, selected=None, index=None):
    """Change region semantics/memberships only, regenerating dependent map evidence."""
    floors = [Floor.load(f) for f in data["floor_maps"]]
    index = view_index(data,floors) if index is None else index
    selected = list(index) if selected is None else selected
    validate_review(review,data,index,selected)
    result = deepcopy(data)
    nodes = result["geometry"]["nodes"]; regions = result["semantic"]["regions"]
    before_count = len(regions)
    retired = set(); records = {}
    for rid,patch in sorted(review["regions"].items()):
        parent = regions[rid]
        if len(patch["parts"]) == 1:
            parent.update(_part_fields(patch["parts"][0]))
            records[rid] = {"status":"relabeled","children":[rid]}
            continue
        try:
            children = split_region(rid,parent,patch,next(f for f in floors if f.id==parent["floor"]),nodes,index,result["geometry"]["edges"])
            if set(children) & regions.keys():
                raise ValueError("generated child ID collides with existing region")
        except ValueError as error:
            records[rid]={"status":"retained","reason":str(error),"children":[rid]}
            continue
        for cid,child in children.items():
            for n in child["nodes"]:
                nodes[n]["regions"]=[cid]
        retired.add(rid); del regions[rid]; regions.update(children)
        records[rid]={"status":"split","children":list(children),
                      "unlocalized_parent_views":[v for v in parent["evidence_refs"] if v not in index]}
    # rebuild_semantics below recomputes object ownership from the new cells.
    visual={k:v for k,v in result["semantic"]["relations"].items() if v.get("status")=="gpt_visual_relation"}
    dropped=[k for k,v in visual.items() if retired & {v["subject"],v["object"]}]
    for r in regions.values():
        r["label"]=r["category"]
    rebuild_semantics(result,floors)
    result["semantic"]["relations"].update({k:v for k,v in visual.items() if k not in dropped})
    result["region_refinement"]={"protocol":PROTOCOL,"before_regions":before_count,
        "after_regions":len(regions),"parents":records,"retired_regions":sorted(retired),
        "ambiguous_visual_relations_removed":dropped,"selected_view_count":len(selected)}
    result["source"]["region_refinement_protocol"]=PROTOCOL
    # A refined output is a new map. Preserve category, feature and observation
    # facts while removing composed legacy labels, including retained parents.
    result["source"]["region_naming_protocol"]=REGION_NAMING_PROTOCOL
    audit=result.get("semantic_observation_audit")
    if audit is not None:
        audit.update(feature_based_regions=sum(r["category"] in GENERIC and bool(r.get("features")) for r in regions.values()),
                     regions_without_visual_evidence=sum(not r["evidence_refs"] for r in regions.values()))
    if result["semantic"]["entities"].keys()!=data["semantic"]["entities"].keys():
        raise RuntimeError("region refinement changed entity catalogue")
    for eid,obj in result["semantic"]["entities"].items():
        original=data["semantic"]["entities"][eid]
        if {k:v for k,v in obj.items() if k not in {"region","connections","decision_anchor","coarse_anchor"}} != {
                k:v for k,v in original.items() if k not in {"region","connections","decision_anchor","coarse_anchor"}}:
            raise RuntimeError("region refinement changed object evidence or approach positions")
    # Same floor evidence and physical graph are contractual invariants.
    assert result["floor_maps"]==data["floor_maps"]
    assert result["geometry"]["nodes"].keys()==data["geometry"]["nodes"].keys()
    assert result["geometry"]["edges"].keys()==data["geometry"]["edges"].keys()
    for n,row in nodes.items():
        assert all(row[k]==data["geometry"]["nodes"][n][k] for k in ("position","floor","cell","adjacent"))
    for e,row in result["geometry"]["edges"].items():
        assert {k:v for k,v in row.items() if k not in {"events","nearby_entity_ids"}} == {
            k:v for k,v in data["geometry"]["edges"][e].items() if k not in {"events","nearby_entity_ids"}}
    validate_frozen_map(result,"map_only")
    result["region_connectivity_audit"]=audit_region_connectivity(result)
    return result


def prepare(data,capture,traces,dest,limit, *, selector=select_views):
    floors=[Floor.load(f) for f in data["floor_maps"]]
    index=view_index(data,floors)
    cues=room_cues(data,traces,index)
    selected=selector(data,index,cues,limit)
    images=[map_image(data,dest/"whole-map.jpg",region_colors=True)]
    nodes=data["geometry"]["nodes"]
    for offset in range(0,len(selected),8):
        sheet=Image.new("RGB",(4*320,2*364),"#141820"); draw=ImageDraw.Draw(sheet)
        for i,ref in enumerate(selected[offset:offset+8]):
            f,v=ref.split(":",1); x,y=i%4*320,i//4*364
            with Image.open(relpath(capture,data["frames"][f]["views"][v]["rgb"])) as original:
                img=original.convert("RGB"); img.thumbnail((320,320))
                sheet.paste(img,(x+(320-img.width)//2,y+(320-img.height)//2))
            draw.text((x+4,y+322),ref,fill="white")
            draw.text((x+4,y+340),index[ref],fill="white")
        images.append(save_jpeg(sheet,dest/f"views-{offset//8:03}.jpg"))
    context={"scene":data["source"]["scene"],"schema":{"scene":"exact scene ID",
        "regions":{"existing_parent_id":{"parts":[{"category":"room type","features":[],
          "status":"confirmed or uncertain","evidence_refs":["supplied frame:view"]}],
          "boundary_kind":"only for split: "+"/".join(sorted(BOUNDARIES)),
          "boundary_evidence":["supplied frame:view; only for split"]}}},
        "map_legend":"Colors distinguish existing geometric basins, dark is blocked, gray is unknown; node IDs identify actual geometry stations. A colored region is not a confirmed room.",
        "regions":{rid:{"label":r["label"],"floor":r["floor"],"area_m2":r["area_m2"],
                    "views":{ref:(index.context(ref,nodes) if hasattr(index,"context") else
                                  {"node":index[ref],"position":nodes[index[ref]]["position"]})
                             for ref in selected if ref in r["evidence_refs"]}}
                   for rid,r in data["semantic"]["regions"].items()
                   if set(selected)&set(r["evidence_refs"])},
        "provisional_room_cues":[c for c in cues if c["ref"] in selected],
        "selected_view_refs":selected,"image_manifest":[p.name for p in images]}
    write_json(dest/"region_review_request.json",{"system":PROMPT,"input":context})
    return context,images,index


from ..performance import timed

@timed("region_refinement")
def run_refinement(data,capture,traces,dest,cfg):
    """Run a separate GPT spatial review using only captured mapping evidence."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    context,images,index=prepare(data,capture,traces,dest,cfg.get("max_visual_review_views",72))
    from .review_cache import review_settings
    teacher=MappingTeacher("gpt",review_settings(cfg,capture,region=True),dest)
    for attempt in range(cfg["max_calls_total"]):
        raw=teacher.json_request(PROMPT,context,images)
        write_json(dest/f"raw-region-review-{attempt+1}.json",raw)
        try:
            result=refine_regions(data,raw,context["selected_view_refs"],index)
            teacher.accept_review(PROMPT,context,images,raw)
            break
        except (ValueError,KeyError,TypeError,IndexError) as error:
            teacher.reject_review(PROMPT,context,images)
            context={**context,"correction_attempt":attempt+1,"validation_error":str(error)[:500]}
    else:
        raise ValueError("region review did not validate; original map is unchanged")
    write_json(dest/"region_review.json",raw)
    result["source"]["region_review_sha256"]=file_digest(dest/"region_review.json")
    write_json(dest/"region_refinement.json",result["region_refinement"])
    write_json(dest/"region_connectivity_audit.json",result["region_connectivity_audit"])
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--capture",help="Optional relocated original capture with unchanged frame and trace hashes")
    parser.add_argument("--config",default="configs/main.json")
    parser.add_argument("--within-parent",action="store_true",help="Legacy within-parent subdivision ablation only")
    args=parser.parse_args(argv)
    from ..run_identity import require_current_revision
    data=read_json(args.map)
    require_current_revision(data["source"])
    if data.get("schema_version")!=7:
        raise ValueError("region-only refinement requires a schema 7 frozen map")
    validate_frozen_map(data,"map_only")
    dest=Path(args.output)
    if (dest/"map.json").exists():
        raise FileExistsError("refined map already exists; choose a fresh output directory")
    from ..performance import run_metrics
    with run_metrics(dest, "refine-regions"):
        dest.mkdir(parents=True,exist_ok=True)
        capture=Path(args.capture or data["capture_root"]).resolve()
        for key,name in (("frames_sha256","frames.json"),("teacher_trace_sha256","teacher_trajectories.jsonl")):
            if data["source"].get(key)!=file_digest(capture/name):
                raise ValueError("capture evidence differs from original frozen map")
        data["capture_root"]=str(capture)
        traces=read_traces(capture/"teacher_trajectories.jsonl")
        if args.within_parent:
            if data["semantic"].get("region_groups"):
                raise ValueError("legacy within-parent ablation is not supported on hierarchical input")
            result=run_refinement(data,capture,traces,dest,read_json(args.config)["review"])
        else:
            from .global_regions import run_global_review
            result=run_global_review(data,capture,traces,dest,read_json(args.config)["review"])
            validate_frozen_map(result,"map_only")
        result["source"]["region_parent_map_sha256"]=file_digest(args.map)
        write_json(dest/"map.json",result)
        write_json(dest/"construction.json",summarize(result))
        write_json(dest/"region_refinement.json",result["region_refinement"])
