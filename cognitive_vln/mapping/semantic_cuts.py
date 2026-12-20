"""RGB and plan strokes change semantic connectivity only. Never edit Floor or motion edges."""
from math import hypot
import numpy as np

from ..habitat import camera_points
from ..io import relpath


def project(row, points, depth):
    """Intersect rays with the base plane and require local depth support."""
    cam = {**row["camera_intrinsics"], **row["camera_pose_world"]}
    h,w = depth.shape
    if (w,h) != (cam["width"],cam["height"]):
        raise ValueError("depth size mismatch")
    y = row["robot_pose_world"]["position"][1]
    origin = np.asarray(cam["position"])
    u,v = np.asarray(points).T * np.array([[w-1],[h-1]])
    rays = camera_points(u,v,np.ones(len(u)),cam)-origin
    out = []
    for x,z,ray in zip(u,v,rays):
        if ray[1] >= -1e-4 or origin[1] <= y:
            raise ValueError("floor not visible")
        d = (y-origin[1])/ray[1]
        i,j = round(x),round(z)
        window = depth[max(0,j-3):j+4,max(0,i-3):i+4]
        if np.count_nonzero((window>0) & (np.abs(window-d)<=max(.15,.05*d))) < 3:
            raise ValueError("unverified floor depth")
        out.append((origin+d*ray)[[0,2]].tolist())
    if any(hypot(a[0]-b[0],a[1]-b[1])<.05 for a,b in zip(out,out[1:])):
        raise ValueError("degenerate boundary")
    return out


def edit_cuts(edits, state, request, root):
    from .build import load_depth
    cuts = dict(state.get("semantic_cuts",{}))
    offered = request.get("boundary_map",{})
    refs = set(request["joint_evidence_refs"])
    touched = set()
    for e in edits:
        if e.op=="add":
            key = f"B{state['revision']+1}_{len(touched)}"
        else:
            key = e.id
            if key not in cuts or key not in offered or key in touched:
                raise ValueError("use a displayed boundary ID once")
        touched.add(key)
        if e.op=="remove":
            del cuts[key]
            continue
        if e.op=="confirm":
            if not cuts[key].get("xz") or not offered[key]["separates"]:
                raise ValueError("update the incomplete floor boundary first")
            cuts[key] = dict(cuts[key], confirmed=True)
            continue
        row = state["evidence_index"].get(e.ref,{})
        if (not e.kind or e.ref not in refs or row.get("frame_id")!=request["frame"]
                or row.get("source")=="matterport3d_original_rgbd" or not row.get("rgb_sha256")
                or not row.get("robot_pose_world") or not 2<=len(e.points)<=6):
            raise ValueError("boundary requires current measured RGB and 2-6 floor points")
        line = dict(kind=e.kind, ref=e.ref, points=e.points, sides=e.sides,
                    y=row["robot_pose_world"]["position"][1], confirmed=False)
        try:
            if not row.get("depth_sha256"):
                raise ValueError("missing depth evidence")
            depth = load_depth(relpath(root,row["depth_path"])).squeeze()
            line["xz"] = project(row,e.points,depth)
        except (OSError,KeyError,TypeError,ValueError) as error:
            line["pending"] = str(error)[:80]
            if key in cuts and cuts[key].get("xz"):
                cuts[key] = dict(cuts[key], pending_edit=line)
                continue
        cuts[key] = line
    return cuts


def edit_partition(rgb, plan, state, request, root, floor):
    """Validate both tools atomically against the floor displayed for this turn."""
    if not rgb and not plan:
        return None
    original = state.get("semantic_cuts", {})
    offered = request.get("boundary_map", {})
    edited = set()
    for stroke in [*rgb, *plan]:
        if stroke.op == "add":
            continue
        key = stroke.id
        if key in edited or key not in offered or key not in original:
            raise ValueError("use each displayed boundary ID once across both tools")
        if original[key].get("confirmed") and stroke.op != "confirm":
            raise ValueError(f"preserve confirmed boundary {key}")
        edited.add(key)
    cuts = edit_cuts(rgb, state, request, root) if rgb else dict(original)
    if not plan:
        return cuts
    projection = request.get("map_selection") or request.get("boundary_projection")
    if floor is None or not projection or projection["layer"] != floor.id:
        raise ValueError("map_boundary_edits requires the displayed floor")
    ox, oz = projection["origin"]
    scale = projection["pixels_per_cell"]
    drawn = {}
    for i, stroke in enumerate(plan):
        key = f"M{state['revision']+1}_{i}" if stroke.op == "add" else stroke.id
        if stroke.op != "add" and key not in on_floor(original, floor):
            raise ValueError("boundary not on the displayed floor")
        if stroke.op == "remove":
            del cuts[key]
            continue
        if stroke.op == "confirm":
            if not offered[key].get("separates"):
                raise ValueError(f"map_boundary_edits.{i}: update the incomplete boundary first")
            cuts[key] = dict(cuts[key], confirmed=True)
            continue
        xz = []
        for u, v in stroke.points:
            x, z = u*projection["width"], v*projection["height"]
            if z > projection["map_height"]:
                raise ValueError(f"map_boundary_edits.{i}.points: keep endpoints above the map legend")
            xz.append([float((ox+x/scale)*floor.cell), float((oz+z/scale)*floor.cell)])
        if any(hypot(a[0]-b[0],a[1]-b[1]) < .05 for a,b in zip(xz,xz[1:])):
            raise ValueError(f"map_boundary_edits.{i}.points: degenerate boundary")
        cuts[key] = dict(kind=stroke.kind, sides=stroke.sides, y=floor.y, xz=xz, confirmed=False,
                         source="local_grid", ref=request["observed_map"], points=stroke.points)
        drawn[key] = i
    cells = set(map(tuple, np.argwhere(floor.nav)))
    _, used = components(floor, cells, cuts)
    for key, i in drawn.items():
        if key not in used:
            raise ValueError(f"map_boundary_edits.{i}.points: span the full opening to separate measured floor, or omit this edit")
    if any(row["confirmed"] and key not in used for key,row in on_floor(cuts,floor).items()
           if offered.get(key,{}).get("separates")):
        raise ValueError("preserve confirmed separations")
    return cuts


def on_floor(cuts, floor):
    return {k:r for k,r in cuts.items() if abs(r["y"]-floor.y)<.22}


def components(floor, cells, cuts, pairs=None):
    """Cut links crossing a stroke, including diagonals. Use a consistent half-open side."""
    segments = [(key,a,b) for key,r in on_floor(cuts,floor).items()
                for a,b in zip(r.get("xz",[]),r.get("xz",[])[1:])]
    blocked = {}
    def side(a,b,p):
        return (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0])
    def point(c):
        x,_,z = floor.xyz(c)
        return x,z
    for key,a,b in segments:
        # Limit intersection tests to links near the measured segment.
        start,end = np.array([a,b])/floor.cell-floor.origin
        steps = max(1,int(np.linalg.norm(end-start)*2))
        near = {(int(x)+dx,int(z)+dz) for x,z in np.linspace(start,end,steps+1)
                for dx in range(-2,3) for dz in range(-2,3)}
        for c in near & cells:
            p = point(c)
            for n,_ in floor.neighbors(c,distances=False):
                if n<=c or n not in cells:
                    continue
                q = point(n)
                if side(a,b,p)!=side(a,b,q) and side(p,q,a)!=side(p,q,b):
                    blocked.setdefault((c,n),set()).add(key)
    pending = set(cells)
    parts,owner = [],{}
    while pending:
        first=min(pending)
        pending.remove(first)
        part={first}
        stack=[first]
        while stack:
            c=stack.pop()
            for n,_ in floor.neighbors(c,distances=False):
                if n in pending and (min(c,n),max(c,n)) not in blocked:
                    pending.remove(n)
                    part.add(n)
                    stack.append(n)
        owner.update(dict.fromkeys(part,len(parts)))
        parts.append(part)
    effective = set()
    for (a,b),keys in blocked.items():
        if owner[a]==owner[b]:
            continue
        effective.update(keys)
        if pairs is not None:
            for key in keys:
                pairs.setdefault(key,set()).add(tuple(sorted((owner[a],owner[b]))))
    return parts,effective


def overlay(floor, cuts, draw, scale, lo, image_size, *, areas=None):
    local = on_floor(cuts,floor)
    parts,used = components(floor,set(map(tuple,np.argwhere(floor.nav))),local)
    if areas is not None:
        for i,part in enumerate(parts):
            areas.update(dict.fromkeys(part,i))
    if len(parts)>1:
        for i,part in enumerate(parts):
            color = ("#8ed0bf","#f4c37c","#95b9ee","#d5a6dc","#df9d93")[i%5]
            for p in part:
                x,z = (np.asarray(p)+floor.origin-lo)*scale
                draw.rectangle((x,z,x+scale-1,z+scale-1),fill=color)
    result = {}
    for key,r in local.items():
        if r.get("xz"):
            pts = [tuple((np.array(p)/floor.cell-lo)*scale) for p in r["xz"]]
            draw.line(pts,fill="#52288c" if key in used else "#d55c00",width=3)
            draw.text(pts[0],key,fill="black",stroke_width=1,stroke_fill="white")
        result[key] = dict(kind=r["kind"],sides=r["sides"],confirmed=r["confirmed"],
                           separates=key in used,ref=r["ref"],
                           points=[[round(float((v/floor.cell-o)*scale/n),5) for v,o,n in zip(p,lo,image_size)]
                                   for p in r.get("xz",[])],
                           pending=r.get("pending") or r.get("pending_edit",{}).get("pending"))
    return result


def room_markers(floor, state, *, areas=None, labels=None):
    """Anchor each label at an actual interior visit, never at a distant sighting."""
    from hashlib import sha256
    from ..semantic.candidate_resolver import evidence_matches
    rows = state.get("evidence_index", {})
    markers = {}
    for rid, room in sorted(state.get("working_regions", {}).items()):
        if room.get("semantic_status") != "gpt_assessed" or not room.get("category"):
            continue
        cells = set()
        visits = {}
        for ref in room.get("inside_evidence_refs", []):
            row = rows.get(ref, {})
            pos = (row.get("robot_pose_world") or {}).get("position")
            if not pos or abs(pos[1]-floor.y) >= .22 or not evidence_matches(room, ref, row):
                continue
            cell = floor.index(pos)
            if floor.contains(cell):
                cells.add(cell)
                if labels is not None:
                    visits.setdefault(areas[cell],{}).setdefault(row["frame_id"],ref)
        if not cells:
            continue
        center = np.mean(sorted(cells), axis=0)
        anchor = min(cells, key=lambda c: (np.linalg.norm(c-center), c))
        digest = sha256(rid.encode()).hexdigest().upper()
        tag = "R"+digest[:4]
        while tag in markers:
            tag += digest[len(tag)-1]
        markers[tag] = (rid, room["category"], anchor)
        if labels is not None:
            label=labels[tag]=dict(region_id=rid,category=room["category"],area=areas[anchor])
            # One tag can hide visits on opposite sides of a newer cut. Offer
            # one existing recall ref per frame only when there is a conflict.
            if len(visits)>1:
                label["inside_visits_by_area"]={str(i):sorted(group.values()) for i,group in visits.items()}
    return markers


def draw_room_markers(image, floor, markers, scale, lo, reserved):
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    occupied = list(reserved)
    width, height = image.width, image.height-28
    for tag, (_, name, anchor) in markers.items():
        x, z = (np.asarray(anchor)+floor.origin-lo+.5)*scale
        label = f"{tag} {name}"
        w = int(draw.textlength(label))+10
        if w > width:
            label, w = tag, int(draw.textlength(tag))+10
        # Prefer a short leader and avoid covering the robot or other labels.
        for offset in (-24, 8, -44, 28, -64, 48):
            a = max(0, min(width-w, int(x-w/2)))
            b = int(z+offset)
            box = (a,b,a+w,b+16)
            if b < 14 or b+16 >= height or any(
                a < r and a+w > l and b < bottom and b+16 > top
                for l,top,r,bottom in occupied
            ):
                continue
            occupied.append(box)
            draw.line((x,z,a+w/2,b+8),fill="#243448",width=1)
            draw.ellipse((x-2,z-2,x+2,z+2),fill="#243448")
            draw.rounded_rectangle(box,radius=4,fill="#243448")
            draw.text((a+4,b+1),label,fill="white")
            break
