"""One post-exploration review. The model groups measured stations, never draws geometry."""
from copy import deepcopy

from ..io import read_json, write_json, relpath, digest
from ..mapping.geometry import Floor
from .annotation import partition_regions, region_components
from .region_refine import partition
from .semantic_atoms import region_fields, GENERIC
from .camera_region_binding import safe_anchor
from .review_cache import review_settings

PROTOCOL = "post_exploration_station_review_v1"
PROMPT = """Review all floors once. Images start with numbered navigation maps; colors
are tentative clearance basins, gray obstacles, white unexplored. Numbers identify
measured stations, not rooms. Use passages, narrow openings, photographs, room
observations and landmark positions to confirm, split, merge, rename or adjust
boundaries. Separate disconnected rooms even when their functions match. Consider
open-plan functional boundaries. Do not infer camera membership from visibility alone.
Return only JSON with scene and scopes. scopes maps each supplied scope ID to a list
of final rooms. Each room has id (reuse its online ID if applicable, otherwise null),
category (short English room type), features (0-3 short visual noun phrases),
stations (integer station numbers). Assign each listed station exactly once within
its scope. Each room must be connected via supplied neighbors. For uncertain function
use area with a visual feature. Do not output coordinates or invent stations."""


class StationPlan(dict):
    """Validated internal plan, distinct from raw GPT region seed responses."""


def group_stations(sid, scope, plan, nodes, edges, floor, index):
    ordered = sorted(scope["nodes"])
    groups = [item["stations"] for item in plan["rooms"]]
    if any(not isinstance(g,list) for g in groups):
        raise ValueError("station groups must be lists")
    ids = [i for group in groups for i in group]
    if not groups or not all(groups) or any(type(i) is not int for i in ids) or sorted(ids) != list(range(len(ordered))):
        raise ValueError(f"{sid}: each station must occur exactly once")
    members = [[ordered[i] for i in group] for group in groups]
    for ns in members:
        if len(region_components(nodes, edges, ns)) != 1:
            raise ValueError(f"{sid}: disconnected station group {ns}")
    seeds = [{tuple(nodes[n]["cell"]) for n in ns} for ns in members]
    cells, owners = partition(floor, scope, seeds, clearance_bias=.10)
    leaves = {}
    for i, (item, ns, part) in enumerate(zip(plan["rooms"], members, cells)):
        rid = item["id"]
        if rid in leaves:
            raise ValueError("repeated room identity")
        fields = region_fields(item["category"], item["features"])
        refs = sorted(r for r in scope["evidence_refs"] if r in index and owners.get(index.cell(r)) == i)
        stations = {tuple(nodes[n]["cell"]): n for n in ns}
        # Only real inside views shown to the reviewer can support the label.
        labels = [r for r in refs if r in plan["shown"] and
                  safe_anchor(floor, index.cell(r), stations, part, .95) is not None]
        bounds = [floor.xyz(tuple(fn(axis) for axis in zip(*part)))[::2] for fn in (min, max)]
        leaves[rid] = dict(fields, scope=sid, floor=scope["floor"], parent_region=None,
            status="confirmed" if labels and fields["category"] not in GENERIC else "uncertain",
            source=PROTOCOL, boundary_status="reviewed_stations", nodes=sorted(ns),
            cells=[list(c) for c in sorted(part)], area_m2=round(len(part)*floor.cell**2, 3),
            observed_bounds_xz=bounds, evidence_refs=refs, label_evidence=labels,
            anchors=[max(ns, key=lambda n: nodes[n]["clearance_m"])], entities=[], portals=[])
    return leaves, {}


def station_map(scope, floor, nodes, basins, path):
    from PIL import Image, ImageDraw, ImageFont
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
    for i, basin in enumerate(basins):
        if basin["floor"] == floor.id:
            color = tuple(int(255*c) for c in colorsys.hsv_to_rgb(i*.618 % 1, .48, .95))
            for p in basin["cells"]:
                square(p, color)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, n in enumerate(sorted(scope["nodes"])):
        x, y = ((v+.5)*scale for v in nodes[n]["cell"])
        draw.text((x,y), str(i), anchor="mm", font=font, fill="black", stroke_width=2, stroke_fill="white")
    image.save(path)


def review_stations(scoped, capture, state, cfg, dest, rows, index):
    from ..mapping.teacher_mapping import MappingTeacher
    from .candidate_resolver import evidence_matches
    nodes = scoped["geometry"]["nodes"]
    edges = scoped["geometry"]["edges"]
    floors = {f.id:f for f in map(Floor.load, scoped["floor_maps"])}
    basins = partition_regions(list(floors.values()), deepcopy(nodes))
    scopes = {k:s for k,s in scoped["semantic"]["regions"].items() if s["nodes"] and set(s["evidence_refs"]) & set(index)}
    ctx = dict(scene=scoped["source"]["scene"], phase=PROTOCOL, scopes={}, photos=[],
               rooms={}, landmarks=[], portals=[])
    images = []
    candidates = []
    for sid, scope in sorted(scopes.items()):
        floor = floors[scope["floor"]]
        path = dest / (sid+".png")
        station_map(scope, floor, nodes, basins.values(), path)
        images.append(path)
        numbers = {n:i for i,n in enumerate(sorted(scope["nodes"]))}
        def nearest(position):
            return min(numbers, key=lambda n: sum((a-b)**2 for a,b in zip(nodes[n]["position"],position)))
        ctx["scopes"][sid] = dict(image=len(images), floor=floor.id,
            stations=[dict(number=i, cell=nodes[n]["cell"], neighbors=sorted(
                numbers[edges[e]["to"]] for e in nodes[n]["adjacent"] if edges[e]["to"] in numbers))
                for n,i in numbers.items()])
        for obj in state.get("entities",{}).values():
            p = obj.get("position")
            if p and obj.get("semantic_status")=="gpt_assessed" and abs(p[1]-floor.y)<1.5:
                ctx["landmarks"].append([sid,numbers[nearest(p)],obj.get("category"),p])
        refs = sorted(set(scope["evidence_refs"]) & set(index))
        online = state["working_regions"]
        for rid, room in sorted(online.items()):
            inside = sorted(r for r in set(room["inside_evidence_refs"]) & set(refs) if evidence_matches(room,r,rows[r]))
            if inside:
                ctx["rooms"][rid] = dict(scope=sid, category=room["category"], features=room["features"],
                    stations=sorted({numbers[index[r]] for r in inside}))
                candidates.append(inside)
        for basin in basins.values():
            group = [r for r in refs if index[r] in basin["nodes"]]
            if group:
                candidates.append(group)
        for pid, portal in sorted(state["working_portals"].items()):
            found = sorted(set(portal["evidence_refs"]) & set(refs))
            if found:
                ctx["portals"].append([sid,pid,portal["description"],portal["candidate_region_ids"],
                                       sorted({numbers[index[r]] for r in found})])
                candidates.append(found)
    from itertools import zip_longest
    photos = {}
    for batch in zip_longest(*candidates):
        for ref in batch:
            if not ref or ref in photos or len(photos)>=cfg["review"].get("max_visual_review_views",72):
                continue
            fid, view = ref.split(":",1)
            path = relpath(capture, scoped["frames"][fid]["views"][view]["rgb"])
            if path.is_file():
                photos[ref] = path
                sid = rows[ref]["camera_region"]
                ctx["photos"].append([sid, sorted(scopes[sid]["nodes"]).index(index[ref]),ref])
    if not photos:
        raise ValueError("no measured photographs available for station review")
    ctx["landmark_image_points"] = [
        [landmark.get("proposed_category"),ref,point]
        for landmark in state.get("working_landmarks",{}).values()
        if landmark.get("semantic_status")=="gpt_assessed"
        for ref,point in landmark.get("image_points",{}).items() if ref in photos
    ]
    images.extend(photos.values())
    write_json(dest/"station-request.json",ctx)
    teacher = MappingTeacher("gpt", review_settings(cfg["review"],capture,region=True),dest)
    answer = teacher.json_request(PROMPT,ctx,images)
    write_json(dest/"station-answer.json",answer)
    if answer["scene"] != ctx["scene"] or set(answer["scopes"]) != set(scopes):
        raise ValueError("station review scene or scope mismatch")
    plans, stable = {}, {}
    for sid, items in sorted(answer["scopes"].items()):
        if not isinstance(items,list) or not items:
            raise ValueError("each reviewed scope needs a room list")
        plans[sid] = StationPlan(rooms=deepcopy(items), shown=sorted(photos))
        for i, item in enumerate(plans[sid]["rooms"],1):
            key = f"{sid}.r{i:03d}"
            rid = item["id"]
            if rid is not None and (not isinstance(rid,str) or rid not in state["working_regions"]):
                raise ValueError("unknown online room identity")
            if rid in ctx["rooms"] and ctx["rooms"][rid]["scope"] != sid:
                raise ValueError("room identity moved across physical scopes")
            item["id"] = stable[key] = rid if rid is not None else key
    if len(set(stable.values())) != len(stable):
        raise ValueError("station review reused a room identity")
    return plans, stable, set(photos)


def freeze_after_exploration(agent, root, capture, cfg, traces, meta, frames,
                             floors, nodes, edges, validation, manifest):
    from ..mapping.map_agent_models import MapAgentPhase
    from .map_knowledge_state import atomic_json
    if agent is None:
        raise ValueError("station review requires the active mapping agent")
    dest = root / "spatial_understanding"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "frozen-regions.json"
    signature = digest([PROTOCOL, meta["scene"], manifest, cfg["review"], cfg.get("spatial_understanding"),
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
    result, _ = agent.run_tool("REQUEST_SPATIAL_UNDERSTANDING",
        lambda: agent.run_spatial(data,capture,traces,cfg,dest))
    # Save the reviewed map before any offline worker starts.
    for floor in floors:
        station_map({"nodes":[n for n in nodes if nodes[n]["floor"]==floor.id]},
                    floor,nodes,result["semantic"]["regions"].values(),
                    dest/f"reviewed-floor-{floor.id}.png")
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
