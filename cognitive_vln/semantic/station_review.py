"""Freeze the partitions edited by the online agent without a second model pass."""
from copy import deepcopy

from ..io import read_json, digest
from ..mapping.geometry import Floor
from .annotation import region_components
from ..mapping.semantic_cuts import components, on_floor
from .semantic_atoms import region_fields, GENERIC
from .online_spatial_plan import match_areas

PROTOCOL = "direct_area_freeze_v4"


class StationPlan(dict):
    """Validated internal plan, distinct from raw GPT region seed responses."""


def group_stations(sid, scope, plan, nodes, edges, floor, index):
    ordered = sorted(scope["nodes"])
    groups = [item["stations"] for item in plan["rooms"]]
    if any(not isinstance(g,list) for g in groups):
        raise ValueError("station groups must be lists")
    ids = [i for group in groups for i in group]
    if not groups or any(type(i) is not int for i in ids) or sorted(ids) != list(range(len(ordered))):
        raise ValueError(f"{sid}: each station must occur exactly once")
    members = [[ordered[i] for i in group] for group in groups]
    for ns in members:
        if ns and len(region_components(nodes, edges, ns)) != 1:
            raise ValueError(f"{sid}: disconnected station group {ns}")
    cells = [{tuple(c) for j in item["areas"] for c in plan["areas"][j]["cells"]}
             for item in plan["rooms"]]
    owners = {c:i for i,part in enumerate(cells) for c in part}
    from .region_refine import connected
    if len(owners)!=sum(map(len,cells)) or set(owners)!=set(map(tuple,scope["cells"])) or not all(connected(floor,g) for g in cells):
        raise ValueError("incomplete or disconnected area union")
    leaves = {}
    for i, (item, ns, part) in enumerate(zip(plan["rooms"], members, cells)):
        rid = item["id"]
        if rid in leaves:
            raise ValueError("repeated room identity")
        fields = (dict(category="area",label="area",features=[]) if item.get("ambiguous")
                  else region_fields(item["category"], item["features"]))
        refs = sorted(r for r in scope["evidence_refs"] if r in index and owners.get(index.cell(r)) == i)
        # The identifying photo may have been taken across the doorway.
        labels = item.get("label_refs",[])
        bounds = [floor.xyz(tuple(fn(axis) for axis in zip(*part)))[::2] for fn in (min, max)]
        leaves[rid] = dict(fields, scope=sid, floor=scope["floor"], parent_region=None,
            status="confirmed" if labels and not item.get("ambiguous") and fields["category"] not in GENERIC else "uncertain",
            source=PROTOCOL, boundary_status="online_partition", nodes=sorted(ns),
            cells=[list(c) for c in sorted(part)], area_m2=round(len(part)*floor.cell**2, 3),
            observed_bounds_xz=bounds, evidence_refs=refs, label_evidence=[r for r in labels if r in refs], identity_evidence_refs=labels,
            anchors=sorted(ns,key=lambda n:-nodes[n]["clearance_m"])[:1], entities=[], portals=[])
    return leaves, {}


def station_map(scope, floor, nodes, basins, path, cuts=None):
    from PIL import Image, ImageDraw, ImageFont
    def uv(floor, xz):
        return [((x/floor.cell)-o)/n for x,o,n in zip(xz,floor.origin,floor.nav.shape)]
    import colorsys
    import numpy as np
    scale = 14
    image = Image.new("RGB", tuple(int(n)*scale for n in floor.nav.shape), "white")
    draw = ImageDraw.Draw(image)
    def square(p, color):
        x, y = (int(t)*scale for t in p)
        draw.rectangle((x, y, x+scale-1, y+scale-1), fill=color)
    for p in np.argwhere(floor.occupied):
        square(p, "#c1c8ce")
    basins=list(basins)
    for i, basin in enumerate(basins):
        if basin["floor"] == floor.id:
            color = tuple(int(255*c) for c in colorsys.hsv_to_rgb(i*.618 % 1, .48, .95))
            for p in basin["cells"]:
                square(p, color)
    for key,line in on_floor(cuts or {},floor).items():
        points=[tuple(v*n for v,n in zip(uv(floor,xz),image.size)) for xz in line.get("xz",[])]
        if len(points)>=2:
            draw.line(points, fill="#602695", width=4)
            draw.text(points[0], key, fill="#482075",stroke_width=1,stroke_fill="white")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, basin in enumerate(basins):
        if basin["floor"] != floor.id:
            continue
        center = max(basin["cells"],key=lambda p:floor.clearance[tuple(p)])
        x, y = ((v+.5)*scale for v in center)
        draw.text((x,y), str(i), anchor="mm", font=font, fill="black", stroke_width=2, stroke_fill="white")
    image.save(path)


def station_plans(scoped, state, rows):
    """Replay explicit area bindings without camera-position votes."""
    from .candidate_resolver import evidence_matches
    nodes = scoped["geometry"]["nodes"]
    floors = {f.id:f for f in map(Floor.load, scoped["floor_maps"])}
    scopes = scoped["semantic"]["regions"]
    cuts = state.get("semantic_cuts", {})
    parts, layouts, used = {}, {}, set()
    for sid, scope in sorted(scopes.items()):
        if not scope["nodes"]:
            continue
        floor = floors[scope["floor"]]
        groups, active = components(floor, set(map(tuple,scope["cells"])), cuts)
        used.update(active)
        layouts[sid] = []
        for i, group in enumerate(groups, 1):
            key = f"{sid}.r{i:03d}"
            parts[key] = dict(floor=floor.id, cells=[list(c) for c in sorted(group)],
                              nodes=sorted(n for n in scope["nodes"] if tuple(nodes[n]["cell"]) in group))
            layouts[sid].append(key)

    # Match across every physical scope on each layer before resolving names.
    assigned={}
    for fid,floor in floors.items():
        areas={tuple(c):key for key,part in parts.items() if part["floor"]==fid for c in part["cells"]}
        assigned.update(match_areas(state.get("area_bindings",{}).get(str(fid)),floor,areas))
    unresolved={rid:dict(reason="unassigned_area") for rid in state["working_regions"]}
    plans, stable, selected, conflicts = {}, {}, set(), {}
    for sid, keys in layouts.items():
        order = {n:i for i,n in enumerate(sorted(scopes[sid]["nodes"]))}
        plan = StationPlan(rooms=[], areas=[parts[key] for key in keys])
        for i,key in enumerate(keys):
            rid=assigned.get(key)
            record=state["working_regions"].get(rid,{})
            refs=sorted(ref for ref in record.get("evidence_refs",[])
                        if ref in rows and evidence_matches(record,ref,rows[ref]))
            if not refs or record.get("semantic_status")!="gpt_assessed" or not record.get("category"):
                if rid:
                    unresolved[rid]=dict(reason="missing_semantic_evidence")
                item=dict(id=key,category="area",features=[],ambiguous=True,label_refs=[])
            else:
                unresolved.pop(rid,None)
                item=dict(id=rid,category=record["category"],features=record["features"],label_refs=refs)
                selected.update(refs)
            stable[key] = item["id"]
            plan["rooms"].append(dict(item,areas=[i],stations=[order[n] for n in parts[key]["nodes"]]))
        plans[sid] = plan
    if len(set(stable.values())) != len(stable):
        raise ValueError("duplicate online room identity")
    audit = dict(unresolved_online_regions=unresolved, area_conflicts=conflicts,
                 ineffective_boundary_ids=sorted(set(cuts)-used))
    return plans, stable, selected, audit


def freeze_after_exploration(agent, root, capture, cfg, traces, meta, frames,
                             floors, nodes, edges, validation, manifest):
    from ..mapping.map_agent_models import MapAgentPhase
    from .map_knowledge_state import atomic_json
    if agent is None:
        raise ValueError("partition freeze requires the active mapping agent")
    dest = root / "spatial_understanding"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "frozen-regions.json"
    signature = digest([PROTOCOL, meta["scene"], manifest, cfg.get("spatial_understanding"),
                        agent.store.state.get("working_regions",{}), agent.store.state.get("working_portals",{}),
                        agent.store.state.get("semantic_cuts",{}),agent.store.state.get("area_bindings",{}),
                        [(n, row["floor"], row["cell"]) for n,row in sorted(nodes.items())],
                        sorted(edges)])
    if checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["signature"] != signature:
            raise ValueError("stale room checkpoint; rebuild geometry")
        return saved
    agent.transition(MapAgentPhase.SPATIAL_UNDERSTANDING)
    graph = deepcopy(dict(nodes=nodes,edges=edges))
    for node in graph["nodes"].values():
        node.update(roles=["transit"], regions=[], entities=[], evidence_refs=[])
    data = dict(source=dict(meta), capture_root=str(capture), frames=frames,
                floor_maps=[f.dictionary() for f in floors], geometry=graph,
                exploration_audit=validation, semantic=dict(regions={},entities={},relations={}))
    result, _ = agent.run_spatial(data,capture,traces,cfg,dest)
    # Save the validated map before any offline worker starts.
    for floor in floors:
        station_map({"nodes":[n for n in nodes if nodes[n]["floor"]==floor.id]},
                    floor,nodes,result["semantic"]["regions"].values(),
                    dest/f"partition-floor-{floor.id}.png", agent.store.state.get("semantic_cuts"))
    saved = dict(signature=signature, semantic={k:v for k,v in result["semantic"].items()
                 if k not in {"entities","relations"}}, region_refinement=result["region_refinement"],
                 source={k:v for k,v in result["source"].items() if k not in meta})
    saved["source"]["station_review_protocol"] = PROTOCOL
    atomic_json(checkpoint,saved)
    return saved


def attach_freeze(data, saved):
    data["source"].update(saved["source"])
    data["region_refinement"] = saved["region_refinement"]
    data["semantic"].update(deepcopy(saved["semantic"]))
    remaining = set(data["geometry"]["nodes"])
    for rid, room in data["semantic"]["regions"].items():
        for n in room["nodes"]:
            remaining.remove(n)
            data["geometry"]["nodes"][n]["regions"] = [rid]
    if remaining:
        raise ValueError("incomplete station partition")
