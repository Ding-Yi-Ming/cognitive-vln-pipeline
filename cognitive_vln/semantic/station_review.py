"""Post-exploration review with bounded plan corrections. Audit the regions already drawn during navigation."""
from copy import deepcopy

from ..io import read_json, write_json, relpath, digest
from ..mapping.geometry import Floor
from .annotation import region_components
from ..mapping.semantic_cuts import components, on_floor
from .semantic_atoms import region_fields, GENERIC
from .camera_region_binding import safe_anchor
from .review_cache import review_settings
from .plan_edits import apply_edits, uv

PROTOCOL = "navigation_partition_review_v2"
PROMPT = """Check the colored areas built during navigation using the supplied views,
online rooms, landmarks and openings. Each number is a whole connected area.
Verify the partition before naming areas. Check shared_areas against the room visit points,
photos and portals. Resolve distinct rooms still joined, especially open functional transitions.
If corrections are supported, return only scene and edits, a list of up to 12 operations.
Each has scope and op. For add give kind (doorway or functional) and points. For update
give id and replacement points. For remove give id only. Edit only unconfirmed strokes.
Use 2-6 [u,v] vertices normalized from the top left of the full indicated plan image,
u right and v down. Span the opening edge to edge. Purple lines are cuts. Never draw walls.
The next turn shows recomputed areas. Recheck them. Never guess or request travel.
When done or no edit rounds remain, return JSON with scene and scopes. If shared_areas
remain, include unresolved_reason describing why further cuts lack evidence. For each supplied scope ID return a list
of rooms with id (reuse online room ID or null), category (short English room type),
features (0-3 visual noun phrases), and areas (integer area numbers). Cover each
number once. Merge adjacent areas only to correct a mistaken unconfirmed boundary.
Preserve confirmed separations. If a boundary is missing or function uncertain use
area with an observed feature. Do not invent a room from a distant view."""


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
    if set(owners)!=set(map(tuple,scope["cells"])) or not all(connected(floor,g) for g in cells):
        raise ValueError("incomplete or disconnected area union")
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
            status="confirmed" if labels and not item.get("ambiguous") and fields["category"] not in GENERIC else "uncertain",
            source=PROTOCOL, boundary_status="reviewed_partition", nodes=sorted(ns),
            cells=[list(c) for c in sorted(part)], area_m2=round(len(part)*floor.cell**2, 3),
            observed_bounds_xz=bounds, evidence_refs=refs, label_evidence=labels,
            anchors=sorted(ns,key=lambda n:-nodes[n]["clearance_m"])[:1], entities=[], portals=[])
    return leaves, {}


def station_map(scope, floor, nodes, basins, path, cuts=None):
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


def review_stations(scoped, capture, state, cfg, dest, rows, index):
    from ..mapping.teacher_mapping import MappingTeacher
    nodes = scoped["geometry"]["nodes"]
    edges = scoped["geometry"]["edges"]
    floors = {f.id:f for f in map(Floor.load, scoped["floor_maps"])}
    cuts=state.get("semantic_cuts",{})
    teacher=MappingTeacher("gpt",review_settings(cfg["review"],capture,region=True),dest)
    feedback=None
    for turn in range(4):
        ctx,images,layouts,photos,scopes=_layout(scoped,capture,state,cfg,dest,rows,index,
                                                nodes,edges,floors,cuts)
        ctx["edit_rounds_left"]=3-turn
        if feedback:
            ctx["edit_feedback"]=feedback
        write_json(dest/f"station-request-{turn}.json",ctx)
        answer=teacher.json_request(PROMPT,ctx,images)
        write_json(dest/f"station-answer-{turn}.json",answer)
        if answer.get("scene")!=ctx["scene"]:
            raise ValueError("station review scene mismatch")
        if not answer.get("edits"):
            if (turn<3 and any(s["shared_areas"] for s in ctx["scopes"].values())
                    and not str(answer.get("unresolved_reason") or "").strip()):
                feedback="Different rooms still share areas. Fix supported gaps or give unresolved_reason."
                continue
            break
        if turn==3:
            raise ValueError("final review requires room assignments")
        try:
            cuts=apply_edits(answer["edits"],scopes,floors,cuts,turn)
            feedback="Applied. Verify the new map and use current area numbers."
        except ValueError as error:
            feedback="No changes applied. "+str(error)[:400]
    write_json(dest/"station-request.json",ctx)
    write_json(dest/"station-answer.json",answer)
    plans,stable,shown=_assign(ctx,answer,layouts,photos,scopes,state)
    return plans,stable,shown,cuts,turn+1


def _layout(scoped,capture,state,cfg,dest,rows,index,nodes,edges,floors,cuts):
    from .candidate_resolver import evidence_matches
    layouts={}
    area_lookup={}
    scopes = {k:s for k,s in scoped["semantic"]["regions"].items() if s["nodes"] and set(s["evidence_refs"]) & set(index)}
    ctx = dict(scene=scoped["source"]["scene"], phase=PROTOCOL, scopes={}, photos=[],
               rooms={}, landmarks=[], portals=[])
    images = []
    candidates = []
    for sid, scope in sorted(scopes.items()):
        floor = floors[scope["floor"]]
        path = dest / (sid+".png")
        pairs={}
        parts,used = components(floor,set(map(tuple,scope["cells"])),cuts,pairs)
        basins = [dict(floor=floor.id,cells=[list(c) for c in sorted(part)],
                       nodes=sorted(n for n in scope["nodes"] if tuple(nodes[n]["cell"]) in part))
                  for part in parts]
        layouts[sid]=basins
        station_map(scope, floor, nodes, basins, path, cuts)
        images.append(path)
        numbers = {n:i for i,g in enumerate(basins) for n in g["nodes"]}
        area_lookup[sid]={c:i for i,g in enumerate(parts) for c in g}
        def nearest(position):
            return min(numbers, key=lambda n: sum((a-b)**2 for a,b in zip(nodes[n]["position"],position)))
        ctx["scopes"][sid] = dict(image=len(images), floor=floor.id,
            boundaries={k:dict(points=[uv(floor,p) for p in r.get("xz",[])],kind=r["kind"],sides=r["sides"],confirmed=r["confirmed"],
                              separates=k in used,between=sorted(pairs.get(k,[]))) for k,r in on_floor(cuts,floor).items()},
            areas=[dict(number=i, size_m2=round(len(g["cells"])*floor.cell**2,2),
                        neighbors=sorted({numbers[edges[e]["to"]] for n in g["nodes"]
                        for e in nodes[n]["adjacent"] if edges[e]["to"] in numbers
                        and numbers[edges[e]["to"]]!=i})) for i,g in enumerate(basins)])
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
                    areas=sorted({area_lookup[sid][index.cell(r)] for r in inside}),
                    visits=[uv(floor,floor.xyz(c)[::2]) for c in sorted({index.cell(r) for r in inside})])
                candidates.append(inside)
        shared={}
        for rid,room in ctx["rooms"].items():
            if room["scope"]==sid:
                for j in room["areas"]:
                    shared.setdefault(str(j),[]).append(rid)
        ctx["scopes"][sid]["shared_areas"]={j:r for j,r in shared.items() if len(r)>1}
        for basin in basins:
            part=set(map(tuple,basin["cells"]))
            group = [r for r in refs if index.cell(r) in part]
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
                ctx["photos"].append([sid, area_lookup[sid][index.cell(ref)],ref])
    if not photos:
        raise ValueError("no measured photographs available for station review")
    ctx["landmark_image_points"] = [
        [landmark.get("proposed_category"),ref,point]
        for landmark in state.get("working_landmarks",{}).values()
        if landmark.get("semantic_status")=="gpt_assessed"
        for ref,point in landmark.get("image_points",{}).items() if ref in photos
    ]
    images.extend(photos.values())
    return ctx,images,layouts,photos,scopes


def _assign(ctx,answer,layouts,photos,scopes,state):
    if answer["scene"] != ctx["scene"] or set(answer["scopes"]) != set(scopes):
        raise ValueError("station review scene or scope mismatch")
    plans, stable = {}, {}
    for sid, items in sorted(answer["scopes"].items()):
        if not isinstance(items,list) or not items:
            raise ValueError("each reviewed scope needs a room list")
        areas=layouts[sid]
        ids=[i for item in items for i in item["areas"]]
        if any(not item["areas"] for item in items) or any(type(i) is not int for i in ids) or sorted(ids)!=list(range(len(areas))):
            raise ValueError("each online area must occur once")
        order={n:i for i,n in enumerate(sorted(scopes[sid]["nodes"]))}
        # Distinct online rooms in an uncut area are unresolved, never silently confirmed.
        claims={}
        for room in ctx["rooms"].values():
            if room["scope"]==sid:
                for j in room["areas"]:
                    claims[j]=claims.get(j,0)+1
        plans[sid] = StationPlan(rooms=deepcopy(items), shown=sorted(photos), areas=areas)
        for i, item in enumerate(plans[sid]["rooms"],1):
            item["ambiguous"]=any(claims.get(j,0)>1 for j in item["areas"])
            item["stations"]=[order[n] for j in item["areas"] for n in areas[j]["nodes"]]
            if any(v["confirmed"] and a in item["areas"] and b in item["areas"]
                   for v in ctx["scopes"][sid]["boundaries"].values() for a,b in v["between"]):
                raise ValueError("review cannot override confirmed cuts")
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
                        agent.store.state.get("semantic_cuts",{}),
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
