"""MP3D hazard recognition benchmark; official labels/poses are evaluation-only.

Run from repository root with .sim/bin/python -m scripts.benchmark_hazards.
No GPT, no training, no production map mutation. Native text SAM request and
detector_marks are identical to the intended online boundary detector.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

GROUPS = ("pool", "water", "rug", "floor", "mirror", "glass")
QUOTA = {"pool": 150, "water": 150, "rug": 180, "floor": 90, "mirror": 30}
WATER = {"water", "swimming_pool"}
FIELDS = ["id", "scene", "object_id", "category", "group", "distance_m",
          "rgb", "depth", "target_mask", "camera", "visible_pixels",
          "water_present", "mask_verified", "note"]

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def group(name):
    s = " ".join(name.lower().replace("_", " ").replace("-", " ").split())
    if re.search(r"\b(swimming pool|pool|swimmingpool)\b", s) and not re.search(r"\b(table|toy|cue|room)\b", s):
        return "pool"
    if re.search(r"\b(water|pond|fountain|waterfall)\b", s) and not re.search(r"\b(bottle|heater|cooler|pipe|tap|dispenser)\b", s):
        return "water"
    if re.search(r"\b(rug|carpet|mat)\b", s):
        return "rug"
    if re.search(r"\b(floor|flooring)\b", s):
        return "floor"
    if re.search(r"\bmirror\b", s):
        return "mirror"
    if re.search(r"\b(glass|window)\b", s):
        return "glass"
    return None

def house_objects(path):
    # Official Matterport .house C/O format; z-up -> Habitat y-up.
    lines = [s.split() for s in path.read_text(encoding="utf-8").splitlines()]
    cats = {int(p[1]): p[3] for p in lines if len(p) >= 6 and p[0] == "C"}
    out = []
    for p in lines:
        if len(p) < 16 or p[0] != "O":
            continue
        name = cats.get(int(p[3]), "")
        g = group(name)
        if not g:
            continue
        x,y,z = map(float, p[4:7])
        out.append({"scene": path.stem, "object_id": int(p[1]), "category": name,
                    "group": g, "center": [x,z,-y],
                    "half_extents": list(map(float, p[13:16]))})
    return out

def inventory(args):
    root = args.scene_root.resolve()
    houses = sorted(root.glob("*/*.house"))
    if not houses:
        raise FileNotFoundError(f"No scene/scene.house under {root}")
    rows, missing = [], []
    for h in houses:
        assets = [h.with_suffix(".glb"), h.with_suffix(".navmesh"),
                  h.with_name(h.stem + "_semantic.ply")]
        if not all(p.is_file() for p in assets):
            missing.append(str(h))
            continue
        rows.extend(house_objects(h))
    counts = {}
    for g in GROUPS:
        a = [r for r in rows if r["group"] == g]
        counts[g] = {"objects": len(a), "scenes": len({r["scene"] for r in a})}
    report = {"scene_root": str(root), "houses": len(houses),
              "missing_assets": missing, "counts": counts, "objects": rows}
    save(args.out / "inventory.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "objects"}, indent=2))

def make_sim(path, cfg, gpu):
    import habitat_sim as hs
    import magnum as mn
    from cognitive_vln.scene_assets import resolve_scene_assets
    assets = resolve_scene_assets(path)
    s = hs.SimulatorConfiguration()
    s.scene_id = str(assets.path)
    s.gpu_device_id = gpu
    s.enable_physics = False
    s.load_semantic_mesh = True
    if assets.dataset:
        s.scene_dataset_config_file = str(assets.dataset)
    sensors = cfg["sensors"]
    specs = []
    for name, typ, res in [
        ("rgb", hs.SensorType.COLOR, sensors["rgb_resolution"]),
        ("depth", hs.SensorType.DEPTH, sensors["depth_resolution"]),
        ("semantic", hs.SensorType.SEMANTIC, sensors["rgb_resolution"])]:
        w,h = (res,res) if isinstance(res,int) else res
        spec = hs.CameraSensorSpec()
        spec.uuid = name
        spec.sensor_type = typ
        spec.sensor_subtype = hs.SensorSubType.PINHOLE
        spec.resolution = mn.Vector2i(h,w)
        spec.hfov = mn.Deg(sensors["hfov_deg"])
        spec.position = mn.Vector3(0,sensors["height_m"],0)
        specs.append(spec)
    a = hs.agent.AgentConfiguration()
    a.height = sensors["agent_height_m"]
    a.radius = sensors["radius_m"]
    a.sensor_specifications = specs
    sim = hs.Simulator(hs.Configuration(s,[a]))
    if not sim.pathfinder.load_nav_mesh(str(assets.navmesh)):
        sim.close()
        raise RuntimeError(f"Cannot load official NavMesh: {assets.navmesh}")
    sim.seed(cfg["seed"])
    sim.pathfinder.seed(cfg["seed"])
    return sim

def candidate_poses(sim, row, rng):
    # Evaluation sampling only, not exploration. Scan radii around target,
    # reject snapped poses on other floors and duplicates.
    center = np.asarray(row["center"], dtype=float)
    seen = []
    angles = np.arange(0, 360, 30).tolist()
    rng.shuffle(angles)
    for angle in angles:
        for radius in (1., 2., 3., 4.):
            t = math.radians(angle)
            probe = center + [radius*math.cos(t), 0, radius*math.sin(t)]
            pos = np.asarray(sim.pathfinder.snap_point(probe.astype(np.float32)), dtype=float)
            if not np.isfinite(pos).all() or abs(pos[1]-center[1]) > 1.8:
                continue
            if np.linalg.norm((pos-probe)[[0,2]]) > .7:
                continue
            dist = np.linalg.norm((pos-center)[[0,2]])
            if not .65 <= dist <= 5. or any(np.linalg.norm(pos-p) < .5 for p in seen):
                continue
            seen.append(pos)
            delta = center-pos
            yaw = math.atan2(-delta[0],-delta[2])
            yield pos, yaw, float(dist)

def render_view(sim, cfg, row, pos, yaw):
    import habitat_sim as hs
    from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs
    a = sim.get_agent(0)
    state = hs.AgentState()
    state.position = pos.astype(np.float32)
    state.rotation = quat_from_coeffs(np.array([0,math.sin(yaw/2),0,math.cos(yaw/2)]))
    a.set_state(state, is_initial=True)
    obs = sim.get_sensor_observations()
    rgb = obs["rgb"][...,:3].copy()
    d = np.clip(obs["depth"],cfg["sensors"].get("depth_min_m",0),cfg["sensors"]["depth_max_m"]).copy()
    sem = np.asarray(obs["semantic"]).squeeze()
    # MP3D semantic sensor uses object index. Cross-check scene object's ID.
    oid = row["object_id"]
    objects = sim.semantic_scene.objects
    obj = objects[oid] if 0 <= oid < len(objects) else None
    matched = obj is not None and str(obj.id).split("_")[-1] == str(oid)
    mask = (sem == oid) if matched else np.zeros(rgb.shape[:2], dtype=bool)
    depth_state = a.get_state().sensor_states["depth"]
    h,w = d.shape[:2]
    f = w/(2*math.tan(math.radians(cfg["sensors"]["hfov_deg"])/2))
    camera = {"position": list(map(float,depth_state.position)),
              "rotation_xyzw": quat_to_coeffs(depth_state.rotation).tolist(),
              "fx": f, "fy": f, "cx": (w-1)/2, "cy": (h-1)/2,
              "width": w, "height": h, "foot": pos.tolist(),
              "depth_units": "m", "semantic_id_verified": bool(matched)}
    return rgb,d,mask,camera

def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def review_html(out, rows):
    import html
    # Static blind contact sheet. No SAM predictions on this page.
    body = []
    for r in rows:
        info = html.escape(f"{r['id']} | {r['scene']} | {r['category']} | {r['distance_m']}m")
        body.append(f'<article><a href="{html.escape(r["rgb"])}" target="_blank"><img loading="lazy" src="{html.escape(r["rgb"])}"></a><p>{info}</p></article>')
    (out/"review.html").write_text('<meta charset="utf-8"><style>body{font:14px sans-serif}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}img{width:100%;image-rendering:auto}article{border:1px solid #aaa;padding:5px}</style><h1>Blind candidate review (not ground truth)</h1><p>In review.csv label water_present as yes/no/uncertain; mask_verified=yes only if target mask is a valid visible water/pool mask. Review all visible water, not only the target object.</p><main>'+"".join(body)+"</main>",encoding="utf-8")

def benchmark_config(args):
    from cognitive_vln.mapping.capture_profile import capture_sensors
    cfg = load(args.config)
    if args.rgb_resolution is not None:
        cfg["mapping"]["capture_rgb_resolution"] = args.rgb_resolution
    cfg["sensors"] = capture_sensors(cfg)
    return cfg

def check_existing_resolution(out, cfg, rows):
    """Do not silently mix 224 and 648 pixel images in one candidate set."""
    if (out/"frozen.json").exists():
        raise ValueError("Cannot modify a frozen benchmark; use a new output directory")
    resolution=cfg["sensors"]["rgb_resolution"]
    expected=(resolution,resolution) if isinstance(resolution,int) else tuple(resolution)
    for row in rows:
        with Image.open(out/row["rgb"]) as im:
            if im.size!=expected:
                raise ValueError(f"Existing sample {row['id']} is {im.size}, expected {expected}; use a fresh --out")

def render(args):
    inv = load(args.out/"inventory.json")
    cfg = benchmark_config(args)
    rng = random.Random(args.seed)
    root = Path(inv["scene_root"])
    # Round-robin by scene within each group, preserving broad physical diversity.
    groups = defaultdict(lambda: defaultdict(list))
    for r in inv["objects"]:
        if r["group"] in QUOTA:
            groups[r["group"]][r["scene"]].append(r)
    schedule = defaultdict(list)
    quotas = {g: max(1, math.ceil(n*args.oversample*args.count/600)) for g,n in QUOTA.items()}
    # Select all scarce water/pool targets; bound number of abundant floor/rug
    # instances before rendering. Oversample candidate inventory, not labels.
    for g, scene_rows in groups.items():
        keys = sorted(scene_rows)
        rng.shuffle(keys)
        for scene in keys:
            rng.shuffle(scene_rows[scene])
        q = deque(keys)
        chosen = 0
        limit = max(quotas[g]*2, 1)
        while q and chosen < limit:
            scene = q.popleft()
            schedule[scene].append(scene_rows[scene].pop())
            chosen += 1
            if scene_rows[scene]:
                q.append(scene)
    rows = []
    counts = Counter()
    manifest = args.out/"candidates.json"
    if manifest.exists():
        rows = load(manifest)
        counts.update(r["group"] for r in rows)
    check_existing_resolution(args.out,cfg,rows)
    done = {(r["scene"],int(r["object_id"])) for r in rows if r["group"]!="history"}
    failures = []
    scene_order = sorted(schedule)
    rng.shuffle(scene_order)
    scene_order.sort(key=lambda s:(s!="VVfe2KiqLaN",s!="17DRP5sb8fy"))
    scene_counts = Counter((r["scene"],r["group"]) for r in rows)
    scene_cap = {g: max(args.max_views, math.ceil(2*n/max(1,len(groups[g]))))
                 for g,n in quotas.items()}
    for scene in scene_order:
        if all(counts[g]>=n for g,n in quotas.items()):
            break
        targets = [r for r in schedule[scene] if counts[r["group"]]<quotas[r["group"]]
                   and (scene,r["object_id"]) not in done]
        if not targets:
            continue
        print(f"Rendering {scene}: {len(targets)} candidates; accepted {dict(counts)}",flush=True)
        try:
            sim = make_sim(root/scene/(scene+".glb"),cfg,args.gpu)
        except Exception as e:
            failures.append({"scene":scene,"error":repr(e)})
            continue
        try:
            for r in targets:
                g = r["group"]
                saved = 0
                # Allow a small number of visually plausible missing-semantic
                # pool candidates; black water often lacks a valid mesh label.
                for pos,yaw,dist in candidate_poses(sim,r,rng):
                    if (saved>=args.max_views or counts[g]>=quotas[g] or
                            scene_counts[scene,g]>=scene_cap[g]):
                        break
                    rgb,d,m,cam = render_view(sim,cfg,r,pos,yaw)
                    visible = int(m.sum())
                    # Keep the same minimum visible image fraction as the 224 baseline.
                    min_pixels=math.ceil(args.min_pixels*m.size/(224*224))
                    if visible < min_pixels and not (g in ("pool","water") and saved < 2):
                        continue
                    if np.mean(rgb.max(axis=-1)<8)>.90:
                        continue
                    ident = f"{scene}_{r['object_id']}_{saved:02}"
                    folder = args.out/"samples"/ident
                    folder.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(rgb).save(folder/"rgb.jpg",quality=91)
                    np.savez_compressed(folder/"depth.npz",depth=d)
                    Image.fromarray(m.astype(np.uint8)*255).save(folder/"target_mask.png")
                    save(folder/"camera.json",cam)
                    row = {"id":ident,"scene":scene,"object_id":r["object_id"],"category":r["category"],
                           "group":g,"distance_m":round(dist,3),"visible_pixels":visible,
                           **{k:str((folder/v).relative_to(args.out)) for k,v in
                              {"rgb":"rgb.jpg","depth":"depth.npz","target_mask":"target_mask.png","camera":"camera.json"}.items()},
                           "water_present":"","mask_verified":"","note":""}
                    rows.append(row)
                    counts[g]+=1
                    scene_counts[scene,g]+=1
                    saved+=1
                done.add((scene,r["object_id"]))
                save(manifest,rows)
        except Exception as e:
            failures.append({"scene":scene,"error":repr(e)})
        finally:
            sim.close()
    old = {r["id"]:r for r in read_csv(args.out/"review.csv")} if (args.out/"review.csv").exists() else {}
    for r in rows:
        for k in ("water_present","mask_verified","note"):
            r[k]=old.get(r["id"],{}).get(k,"")
    write_csv(args.out/"review.csv",rows)
    review_html(args.out,rows)
    save(args.out/"render_report.json",{"counts":dict(counts),"targets":quotas,"failures":failures,
         "config":cfg["sensors"],"seed":args.seed,"max_views_per_object":args.max_views})
    print("Review",args.out/"review.html",args.out/"review.csv","counts",dict(counts),flush=True)

def historical(args):
    """Re-render two historical negative views and a known scene-2 station.
    Scene-2 heading is unknown; inspect twelve headings separately.
    """
    cfg=benchmark_config(args)
    root=Path(load(args.out/"inventory.json")["scene_root"])
    manifest=args.out/"candidates.json"
    existing=load(manifest) if manifest.exists() else []
    check_existing_resolution(args.out,cfg,existing)
    rows=[r for r in existing if r["group"]!="history"]
    stations={
        "17DRP5sb8fy":[
            ("f00363-left",[-5.41710090637207,.07244700193405151,-1.4207545518875122],
             2*math.atan2(.13052624464035034,-.9914448857307434)),
            ("f00927-front",[2.3672099113464355,.07244700193405151,-4.303619861602783],
             2*math.atan2(.9659258127212524,-.258819043636322))],
        "VVfe2KiqLaN":[(f"view132-yaw{deg:03}",[-2.86,-.05,9.85],math.radians(deg))
                         for deg in range(0,360,30)]}
    for scene,poses in stations.items():
        sim=make_sim(root/scene/(scene+".glb"),cfg,args.gpu)
        try:
            for name,requested,yaw in poses:
                pos=np.asarray(requested,dtype=np.float32)
                snap=np.asarray(sim.pathfinder.snap_point(pos))
                if not np.isfinite(snap).all() or np.linalg.norm(snap-pos)>.15:
                    print("Historical station outside NavMesh tolerance",scene,name,flush=True)
                    continue
                actual=pos if scene=="17DRP5sb8fy" else snap
                rgb,d,m,cam=render_view(sim,cfg,{"object_id":-1},actual,yaw)
                ident=f"history_{scene}_{name}"
                folder=args.out/"samples"/ident
                folder.mkdir(parents=True,exist_ok=True)
                Image.fromarray(rgb).save(folder/"rgb.jpg",quality=91)
                np.savez_compressed(folder/"depth.npz",depth=d)
                Image.fromarray(m.astype(np.uint8)*255).save(folder/"target_mask.png")
                save(folder/"camera.json",cam)
                rows.append({"id":ident,"scene":scene,"object_id":name,"category":"historical rerender",
                    "group":"history","distance_m":"","visible_pixels":0,
                    **{k:str((folder/v).relative_to(args.out)) for k,v in
                       {"rgb":"rgb.jpg","depth":"depth.npz","target_mask":"target_mask.png","camera":"camera.json"}.items()},
                    "water_present":"","mask_verified":"","note":""})
        finally:
            sim.close()
    old={r["id"]:r for r in read_csv(args.out/"review.csv")} if (args.out/"review.csv").exists() else {}
    for r in rows:
        for k in ("water_present","mask_verified","note"):
            r[k]=old.get(r["id"],{}).get(k,"")
    save(manifest,rows)
    write_csv(args.out/"review.csv",rows)
    review_html(args.out,rows)
    print("Historical rerenders",sum(r["group"]=="history" for r in rows))

def rerender(args):
    """Matched-pose RGB resolution comparison, with no re-sampling or GPT."""
    if args.source_out is None:
        raise ValueError("rerender requires --source-out")
    source=args.source_out.resolve()
    if source==args.out.resolve():
        raise ValueError("rerender requires a different output directory")
    cfg=benchmark_config(args)
    inv=load(source/"inventory.json")
    root=Path(inv["scene_root"])
    original=load(source/"candidates.json")
    if not original:
        raise ValueError("Empty source candidates")
    manifest=args.out/"candidates.json"
    provenance=args.out/"paired_render_protocol.json"
    protocol={"source":str(source),"source_manifest_sha256":sha(source/"candidates.json"),
              "sensors":cfg["sensors"]}
    rows=load(manifest) if manifest.exists() else []
    if rows and (not provenance.exists() or load(provenance)!=protocol):
        raise ValueError("Cannot mix paired render protocols; use a fresh --out")
    check_existing_resolution(args.out,cfg,rows)
    save(provenance,protocol)
    save(args.out/"inventory.json",inv)
    done={r["id"] for r in rows}
    grouped=defaultdict(list)
    for r in original:
        if r["id"] not in done: grouped[r["scene"]].append(r)
    for scene,items in sorted(grouped.items()):
        sim=make_sim(root/scene/(scene+".glb"),cfg,args.gpu)
        try:
            for old in items:
                old_camera=load(source/old["camera"])
                x,y,z,w=old_camera["rotation_xyzw"]
                if abs(x)>1e-5 or abs(z)>1e-5:
                    raise ValueError("Expected original yaw-only camera rotation")
                pos=np.asarray(old_camera["foot"],dtype=np.float32)
                yaw=2*math.atan2(y,w)
                obj_id=-1 if old["group"]=="history" else int(old["object_id"])
                rgb,d,m,cam=render_view(sim,cfg,{"object_id":obj_id},pos,yaw)
                if (not np.allclose(cam["position"],old_camera["position"],atol=1e-5,rtol=0)
                    or abs(np.dot(cam["rotation_xyzw"],old_camera["rotation_xyzw"]))<.99999
                    or any(not np.isclose(cam[k],old_camera[k]) for k in ("fx","fy","cx","cy","width","height"))):
                    raise ValueError(f"Paired camera calibration changed for {old['id']}")
                folder=args.out/"samples"/old["id"]
                folder.mkdir(parents=True,exist_ok=True)
                Image.fromarray(rgb).save(folder/"rgb.jpg",quality=91)
                np.savez_compressed(folder/"depth.npz",depth=d)
                Image.fromarray(m.astype(np.uint8)*255).save(folder/"target_mask.png")
                save(folder/"camera.json",cam)
                row={**old,"visible_pixels":int(m.sum()),
                     **{k:str((folder/v).relative_to(args.out)) for k,v in
                        {"rgb":"rgb.jpg","depth":"depth.npz","target_mask":"target_mask.png","camera":"camera.json"}.items()},
                     "water_present":"","mask_verified":"","note":""}
                rows.append(row)
                save(manifest,rows)
            print(f"Paired render {scene}: {len(rows)}/{len(original)}",flush=True)
        finally:
            sim.close()
    existing={r["id"]:r for r in read_csv(args.out/"review.csv")} if (args.out/"review.csv").exists() else {}
    for r in rows:
        for k in ("water_present","mask_verified","note"):
            r[k]=existing.get(r["id"],{}).get(k,"")
    write_csv(args.out/"review.csv",rows)
    review_html(args.out,rows)
    save(args.out/"render_report.json",{"counts":dict(Counter(r["group"] for r in rows)),
         "config":cfg["sensors"],"paired_source_count":len(original),"complete":len(rows)==len(original)})
    print("Paired render complete",len(rows),flush=True)

def freeze(args):
    rows = read_csv(args.out/"review.csv")
    # Freeze before inference; exact quota is not required when scarce.
    valid = [r for r in rows if r["water_present"].strip().lower() in ("yes","no")]
    by = defaultdict(list)
    history=[r for r in valid if r["group"]=="history"]
    for r in valid:
        if r["group"]=="history": continue
        by[(r["scene"],r["object_id"],r["water_present"].strip().lower())].append(r)
    rng = random.Random(args.seed)
    selected = []
    for label,budget in (("yes",args.count//2),("no",args.count-args.count//2)):
        keys = sorted(k for k in by if k[-1]==label)
        rng.shuffle(keys)
        q = deque(keys)
        for k in keys: rng.shuffle(by[k])
        while q and budget:
            k=q.popleft()
            selected.append(by[k].pop())
            budget-=1
            if by[k]: q.append(k)
    if not selected or len({r["water_present"].strip().lower() for r in selected})!=2:
        raise ValueError("Both manually verified positive and negative samples are required")
    for r in selected+history:
        r["water_present"]=r["water_present"].strip().lower()
        r["rgb_sha256"]=sha(args.out/r["rgb"])
        r["mask_sha256"]=sha(args.out/r["target_mask"])
    path=args.out/"frozen.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; use a separate output directory for another split")
    save(path,{"samples":selected,"regression_samples":history,"requested":args.count,"seed":args.seed,
               "review_sha256":sha(args.out/"review.csv"),
               "counts":dict(Counter(r["water_present"] for r in selected)),
               "excluded_unreviewed_or_uncertain":len(rows)-len(valid)})
    print("Frozen",len(selected),"samples; labels",Counter(r["water_present"] for r in selected))
    if len(selected)<args.count:
        print("WARNING: verified sample shortage; do not claim a balanced 600-image result.",flush=True)

def mask_from_marks(marks, shape):
    h,w=shape
    im=Image.new("1",(w,h))
    draw=ImageDraw.Draw(im)
    for r in marks:
        if r["category"] in WATER:
            draw.polygon([(int(x*(w-1)),int(y*(h-1))) for x,y in r["polygon"]],fill=1)
    return np.asarray(im,dtype=bool)

def infer(args):
    from cognitive_vln.sam31_detector import open_detector
    from cognitive_vln.mapping.object_vocabulary import HAZARD_CLASSES
    from cognitive_vln.mapping.hazards import detector_marks
    cfg=load(args.config)
    frozen=load(args.out/"frozen.json")
    pred=args.out/"predictions"
    pred.mkdir(exist_ok=True)
    protocol={"manifest_sha256":sha(args.out/"frozen.json"),"config_sha256":sha(args.config),
              "classes":list(HAZARD_CLASSES),"threshold":.55,"mode":"text",
              "request":"native boundary detector, no extra parameters"}
    with open_detector(cfg["mapping"],args.out/"detector.log",automatic=False) as model:
        protocol["detector"]=model.meta
        p=pred/"protocol.json"
        if p.exists() and load(p)!=protocol:
            raise ValueError("Detector or protocol changed; use a fresh output directory")
        save(p,protocol)
        samples=frozen["samples"]+frozen.get("regression_samples",[])
        for i,r in enumerate(samples):
            rgb=args.out/r["rgb"]
            if sha(rgb)!=r["rgb_sha256"]:
                raise ValueError(f"Frozen RGB changed: {rgb}")
            dest=pred/(r["id"]+".json")
            if dest.exists(): continue
            start=perf_counter()
            raw=model.call({"image":str(rgb.resolve()),"classes":list(HAZARD_CLASSES)})
            elapsed=perf_counter()-start
            marks=detector_marks(raw,"front")
            save(dest,{"id":r["id"],"raw":raw,"marks":marks,"seconds":elapsed,
                       "water_detected":any(m["category"] in WATER for m in marks)})
            if i%20==0: print(f"Inference {i+1}/{len(samples)}",flush=True)

def metrics(rows):
    c=Counter()
    for r,p in rows:
        gt=r["water_present"]=="yes"
        found=p["water_detected"]
        c["tp" if gt and found else "fn" if gt else "fp" if found else "tn"]+=1
    tp,fn,fp,tn=(c[k] for k in ("tp","fn","fp","tn"))
    div=lambda n,d:n/d if d else None
    return {"n":len(rows),"tp":tp,"fn":fn,"fp":fp,"tn":tn,"precision":div(tp,tp+fp),
            "recall":div(tp,tp+fn),"false_positive_rate":div(fp,fp+tn),"accuracy":div(tp+tn,len(rows))}

def report(args):
    frozen=load(args.out/"frozen.json")
    pred=args.out/"predictions"
    protocol=load(pred/"protocol.json")
    if protocol["manifest_sha256"]!=sha(args.out/"frozen.json"):
        raise ValueError("Prediction manifest mismatch")
    pairs,missing,ious,errors,history=[],[],[],[],[]
    for r in frozen["samples"]+frozen.get("regression_samples",[]):
        path=pred/(r["id"]+".json")
        if not path.exists():
            missing.append(r["id"]); continue
        if sha(args.out/r["rgb"])!=r["rgb_sha256"] or sha(args.out/r["target_mask"])!=r["mask_sha256"]:
            raise ValueError("Frozen evidence changed")
        p=load(path)
        if r["group"]=="history":
            history.append({"id":r["id"],"gt":r["water_present"],"water_detected":p["water_detected"],"rgb":r["rgb"]})
            continue
        pairs.append((r,p))
        if r["mask_verified"].strip().lower()=="yes" and r["water_present"]=="yes":
            gt=np.asarray(Image.open(args.out/r["target_mask"]).convert("L"))>0
            m=mask_from_marks(p["marks"],gt.shape)
            if gt.any(): ious.append(float((m & gt).sum()/(m|gt).sum()))
        if p["water_detected"]!=(r["water_present"]=="yes"):
            errors.append({"id":r["id"],"scene":r["scene"],"category":r["category"],"group":r["group"],
                           "gt":r["water_present"],"prediction":p["water_detected"],"rgb":r["rgb"]})
    by_group={g:metrics([(r,p) for r,p in pairs if r["group"]==g]) for g in QUOTA}
    # Region recall: any correct positive view detects water, not a guarantee of spatial localization.
    pos=defaultdict(list)
    for r,p in pairs:
        if r["water_present"]=="yes":
            pos[(r["scene"],r["object_id"])].append(p["water_detected"])
    seconds=[p["seconds"] for r,p in pairs]
    summary={"image_metrics":metrics(pairs),"by_candidate_group":by_group,
             "unique_positive_target_groups":len(pos),
             "positive_target_groups_with_any_detection":sum(any(v) for v in pos.values()),
             "verified_target_mask_count":len(ious),"verified_target_mask_mean_iou":float(np.mean(ious)) if ious else None,
             "seconds_mean":float(np.mean(seconds)) if seconds else None,
             "seconds_median":float(np.median(seconds)) if seconds else None,
             "seconds_p95":float(np.percentile(seconds,95)) if seconds else None,
             "missing":missing,"complete":not missing,"errors":errors,"historical_regression":history,
             "scene_count":len({r["scene"] for r,p in pairs})}
    save(args.out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="errors"},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["inventory","render","historical","rerender","freeze","infer","report"])
    p.add_argument("--scene-root",type=Path,default=Path("data/scene_datasets/mp3d"))
    p.add_argument("--config",type=Path,default=Path("configs/main.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-out",type=Path,help="Existing candidate directory for matched-pose rerender")
    p.add_argument("--rgb-resolution",type=int,help="Override mapping RGB resolution for this benchmark only")
    p.add_argument("--seed",type=int,default=173)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--count",type=int,default=600)
    p.add_argument("--oversample",type=float,default=1.5)
    p.add_argument("--max-views",type=int,default=6)
    p.add_argument("--min-pixels",type=int,default=100)
    a=p.parse_args()
    if a.count<2 or a.max_views<1 or a.oversample<1 or a.min_pixels<1 or (a.rgb_resolution is not None and a.rgb_resolution<1):
        p.error("Invalid sampling parameters")
    a.out.mkdir(parents=True,exist_ok=True)
    globals()[a.stage](a)

if __name__=="__main__":
    main()
