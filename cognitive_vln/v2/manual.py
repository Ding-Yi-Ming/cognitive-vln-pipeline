"""Collect RGB-D during genuine instructed traversals with an interactive or GPT Teacher."""
import argparse
from collections import Counter, deque
from pathlib import Path
from time import sleep
from .geometry import Fusion
from .teacher_mapping import MAPPING_PROMPT, MappingTeacher, validate_action
from ..pipeline.teacher import TeacherError
from .coverage import TaskMapMonitor, validate_task_traces
from .task_selection import choose_mapping_task
from .build import load_depth, read_traces
from ..habitat import MOVES

import numpy as np
from PIL import Image, ImageDraw

from ..habitat import Habitat, heading_vector, signed_turn
from ..io import read_json, write_json, relpath
from ..pipeline.cli import locked, scene, select, write_jsonl
from ..pipeline.planning import yaw_from_forward
from ..pipeline.world import Grid, clearance


def panorama(obs):
    return obs.get("views", {"front": obs})


def safe(grid, free, hit, a, b):
    points = clearance(a, b, grid.radius_m)
    start = grid.key(a)
    return all(key == start or key not in hit and (key in free or grid.state(point) == "free")
               for point, key in zip(points, map(tuple, grid.keys(points))))


class Recorder:
    def __init__(self, root, sim, cfg):
        self.root = root
        self.sim = sim
        self.cfg = cfg
        self.grid = Grid(cfg["mapping"]["cell_m"], cfg["mapping"]["floor_bin_m"],
                         cfg["sensors"]["radius_m"] + cfg["mapping"]["safety_margin_m"])
        self.frames = []
        self.traces = []
        self.fresh = set(), set()
        self.failures = Counter()
        self.visits=Counter()
        self.scans=Counter()
        self.survey_history=[]
        self.survey_distance=0.
        self.survey_turns=0
        self.fusion=Fusion(cfg["mapping"]["cell_m"],cfg["sensors"]["radius_m"],
                           cfg["mapping"]["safety_margin_m"],cfg["mapping"]["max_depth_m"])

    def integrate(self, obs):
        pose = self.sim.pose()
        free, hit = set(), set()
        for view, item in panorama(obs).items():
            a, b = self.grid.observe(item["depth"], self.sim.camera(view), pose["position"], self.cfg["mapping"]["max_depth_m"])
            free.update(a)
            hit.update(b)
        self.fresh = free - hit, hit
        self.visits[self.grid.key(pose["position"])]+=1
        self.fusion.visit(pose["position"])

    def save(self, obs, episode, event):
        ident = f"f{len(self.frames):05}"
        folder = self.root / "observations" / ident
        folder.mkdir(parents=True)
        views = {}
        for view, item in panorama(obs).items():
            jpg, depth = folder / f"{view}.jpg", folder / f"{view}.npz"
            Image.fromarray(item["rgb"]).save(jpg, quality=91)
            np.savez_compressed(depth, depth=item["depth"])
            self.fusion.observe(item["depth"],self.sim.camera(view),self.sim.pose()["position"])
            views[view] = {"rgb": str(jpg.relative_to(self.root)), "depth": str(depth.relative_to(self.root)),
                           "camera": self.sim.camera(view)}
        pose=self.sim.pose()["position"]
        self.fusion.visit(pose)
        self.frames.append({"id": ident, "episode_id": episode, "event": event, "pose": self.sim.pose(),
                            "views": views})
        return ident

    def options(self):
        point = self.sim.pose()["position"]
        yaw = yaw_from_forward(self.sim.forward())
        options = {}
        for angle in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            heading = heading_vector(yaw + angle)
            limit = 0
            for step in range(1, 11):
                target = (point + heading * (.25 * step)).tolist()
                if not safe(self.grid, *self.fresh, point, target):
                    break
                limit = step
            if limit:
                options[f"{angle:+d}"] = limit
        return options

    def exploration_context(self, options):
        """Prioritize reachable unknown boundaries, not imagined free cells."""
        current=self.sim.pose()["position"]
        level=self.grid.key(current)[1]
        known={p for p,v in self.grid.cells.items() if p[1]==level and v<0} | {
            p for p in self.grid.traversed if p[1]==level}
        occupied={p for p,v in self.grid.cells.items() if p[1]==level and v>0 and p not in self.grid.traversed}
        start=self.grid.key(current)
        def neighbors(p):
            x,y,z=p
            return ((x-1,y,z),(x+1,y,z),(x,y,z-1),(x,y,z+1))
        costs={start:0}; queue=deque([start])
        while queue:
            p=queue.popleft()
            for q in neighbors(p):
                if q in known and q not in costs and q not in occupied:
                    costs[q]=costs[p]+1; queue.append(q)
        frontier={p for p in costs if any(q not in known and q not in occupied for q in neighbors(p))}
        frontier_cost={p:0 for p in frontier}; pending=deque(frontier)
        while pending:
            p=pending.popleft()
            for q in neighbors(p):
                if q in costs and q not in frontier_cost:
                    frontier_cost[q]=frontier_cost[p]+1;pending.append(q)
        # Avoid giving high frontier score to perspective gaps without a reachable approach.
        yaw=yaw_from_forward(self.sim.forward())
        rows=[]
        for orientation,limit in options.items():
            angle=int(orientation)
            for count in sorted({1,min(limit,3),limit}):
                target=(np.asarray(current)+heading_vector(yaw+angle)*.25*count).tolist()
                p=self.grid.key(target)
                x,y,z=p
                nearby={(x+dx,y,z+dz) for dx in range(-5,6) for dz in range(-5,6) if dx*dx+dz*dz<=25}
                gain=len(nearby-known-occupied)
                distance=frontier_cost.get(p)
                rows.append({"yaw":angle,"steps":count,"frontier_gain_estimate":gain,
                             "visited_endpoint_count":self.visits[p],"frontier_distance_cells":distance})
        rows.sort(key=lambda r:(r["visited_endpoint_count"]>0,-r["frontier_gain_estimate"],
                                r["frontier_distance_cells"] if r["frontier_distance_cells"] is not None else 10**9))
        return {"known_free_cells":len(known),"occupied_cells":len(occupied),
                "reachable_observed_frontier_cells":len(frontier),"candidates":rows}

    def coverage(self,start,monitor,traces):
        return monitor.observe(self.fusion.finalize(),start,traces)

    def scan_options(self):
        p=self.sim.pose()["position"]
        yaw=round(yaw_from_forward(self.sim.forward())/15)*15
        return [a for a in (15,-15,45,-45,90,-90) if not self.scans[(self.grid.key(p),(yaw+a)%360)]]

    def begin_task(self):
        self.survey_history=[]
        self.survey_distance=0.
        self.survey_turns=0

    def can_survey(self):
        settings=self.cfg["mapping"].get("route_survey",{})
        if not settings.get("enabled"): return False
        max_actions=self.cfg["execution"]["max_actions"]
        return (len(self.sim.steps)-1+24+settings.get("reserve_navigation_actions",64)<=max_actions
                and self.survey_turns+24<=int(max_actions*settings.get("max_turn_fraction",.65))
                and (not self.survey_history or self.survey_distance>=settings.get("min_request_distance_m",.75)-1e-6))

    def survey_due(self):
        return self.can_survey() and (not self.survey_history or
            self.survey_distance>=self.cfg["mapping"]["route_survey"].get("interval_m",1.5)-1e-6)

    def survey(self, obs, task_id, reason):
        """Collect four actual directions by official turns; return to original heading."""
        if not self.can_survey(): raise ValueError("route survey unavailable")
        pose=self.sim.pose()
        start_step=len(self.sim.steps)-1
        frames={"front":self.save(obs,task_id,"survey_front")}
        for i in range(1,25):
            obs=self.sim.step("turn_left")
            self.integrate(obs)
            event={6:"left",12:"back",18:"right",24:"return"}.get(i)
            frame=self.save(obs,task_id,"survey_"+(event or "turn"))
            if event and event!="return": frames[event]=frame
        self.survey_turns+=24
        self.survey_distance=0.
        row={"reason":reason,"pose":pose,"start_step":start_step,"end_step":len(self.sim.steps)-1,"frames":frames}
        self.survey_history.append(row)
        return obs,row

    def survey_image(self, row, path):
        # Images are real front-camera captures before and during the rotation.
        canvas=Image.new("RGB",(880,510),"#141820");draw=ImageDraw.Draw(canvas)
        for i,(name,ident) in enumerate(row["frames"].items()):
            frame=next(f for f in reversed(self.frames) if f["id"]==ident)
            x=i%2*440;y=i//2*255
            with Image.open(self.root/frame["views"]["front"]["rgb"]) as original:
                pic=original.convert("RGB");pic.thumbnail((440,224))
                canvas.paste(pic,(x+(440-pic.width)//2,y))
            draw.text((x+5,y+226),name.upper()+" | actual "+ident+":front",fill="white")
        canvas.save(path,quality=90)

    def execute(self, angle, count, task_id, obs):
        start = self.sim.pose()["position"]
        forward = self.sim.forward()
        target_direction = heading_vector(yaw_from_forward(forward) + angle)
        turn = signed_turn(forward, target_direction)
        for _ in range(round(abs(turn) / MOVES["turn_left"])):
            if len(self.sim.steps)-1>=self.cfg["execution"]["max_actions"]:
                return obs,{"moves":0,"failure":"action_budget","start":start,"end":self.sim.pose()["position"]}
            obs = self.sim.step("turn_left" if turn > 0 else "turn_right")
            if self.cfg["mapping"].get("capture_each_action"):
                self.integrate(obs)
                self.save(obs,task_id,"turn")
        self.integrate(obs)
        if count==0:
            self.scans[(self.grid.key(start),round(yaw_from_forward(self.sim.forward())/15)*15%360)]+=1
        advanced = 0
        failure = None
        for _ in range(count):
            if len(self.sim.steps)-1>=self.cfg["execution"]["max_actions"]:
                failure="action_budget"
                break
            before = self.sim.pose()["position"]
            target = (before + self.sim.forward() * .25).tolist()
            if not safe(self.grid, *self.fresh, before, target):
                failure = "depth_guard"
                break
            obs = self.sim.step("move_forward")
            after = self.sim.pose()["position"]
            self.fusion.motion(self.sim.steps[-2:])
            self.survey_distance+=float(np.linalg.norm(np.subtract(after,before)))
            if self.sim.steps[-1]["collided"] or np.linalg.norm(np.subtract(after, before)) < .10:
                failure = "collision"
                if self.cfg["mapping"].get("capture_each_action"):
                    self.integrate(obs)
                    self.save(obs,task_id,"collision")
                break
            advanced += 1
            self.grid.traverse(before, after)
            self.integrate(obs)
            if self.cfg["mapping"].get("capture_each_action") or advanced % 3 == 0:
                self.save(obs, task_id, "forward")
            if self.survey_due():
                # Pause a long macro at an on-route observation station; no extra translation.
                failure="route_survey_checkpoint" if advanced<count else None
                break
        # The next decision records the endpoint even when a macro is interrupted.
        return obs, {"moves": advanced, "failure": failure, "start": start, "end": self.sim.pose()["position"]}


def preview(path, obs, options, position, instruction):
    if "views" not in obs:
        picture=Image.fromarray(obs["rgb"]).resize((440,440),Image.Resampling.NEAREST)
        canvas=Image.new("RGB",(680,510),"#141820");canvas.paste(picture,(120,0))
        draw=ImageDraw.Draw(canvas);draw.text((5,445),"FRONT ONLY | 0.25 m steps: "+str(options),fill="white")
        draw.text((5,464),str([round(p,2) for p in position])+" "+instruction[:95],fill="white")
        draw.text((5,484),instruction[95:200],fill="white");canvas.save(path);return
    canvas = Image.new("RGB", (880, 735), "#141820")
    draw = ImageDraw.Draw(canvas)
    for i, (name, item) in enumerate(panorama(obs).items()):
        x, y = i % 2 * 440, i // 2 * 330
        picture=Image.fromarray(item["rgb"]); picture.thumbnail((440,330))
        canvas.paste(picture,(x+(440-picture.width)//2,y+(330-picture.height)//2))
        draw.rectangle((x, y, x+91, y+17), fill="#101820")
        draw.text((x+3, y+2), name.upper(), fill="white")
    draw.text((8, 666), "Steps (0.25m) by relative yaw (+ left): " + str(options), fill="white")
    draw.text((8, 686), str([round(p, 2) for p in position]) + "   " + instruction[:105], fill="white")
    draw.text((8, 706), instruction[105:220], fill="white")
    canvas.save(path)


def observed_map_preview(rec, path):
    """Use only acquired live sensor evidence; never render reference-only cells."""
    at=rec.grid.key(rec.sim.pose()["position"]); y=at[1]
    cells={p:v for p,v in rec.grid.cells.items() if p[1]==y}
    cells.update({p:-5 for p in rec.grid.traversed if p[1]==y})
    cells.setdefault(at,-5)
    lo=min(p[0] for p in cells)-3,min(p[2] for p in cells)-3
    hi=max(p[0] for p in cells)+4,max(p[2] for p in cells)+4
    scale=max(2,min(9,800//max(hi[0]-lo[0],hi[1]-lo[1])))
    image=Image.new("RGB",((hi[0]-lo[0])*scale,(hi[1]-lo[1])*scale+28),"#d8dce3")
    draw=ImageDraw.Draw(image)
    for (x,_,z),v in cells.items():
        a,b=(x-lo[0])*scale,(z-lo[1])*scale
        color="#70bba2" if v<0 else "#39424b" if v>0 else "#d8dce3"
        if rec.visits[(x,y,z)]: color="#3286ab"
        draw.rectangle((a,b,a+scale-1,b+scale-1),fill=color)
    a,b=(at[0]-lo[0]+.5)*scale,(at[2]-lo[1]+.5)*scale
    draw.ellipse((a-4,b-4,a+4,b+4),fill="#d52b31")
    fx,_,fz=rec.sim.forward();draw.line((a,b,a+fx*scale*4,b+fz*scale*4),fill="#b82024",width=2)
    draw.text((2,image.height-22),"green=observed free; dark=hit; gray=unknown; blue=visited; red=current",fill="#17212a")
    image.save(path,quality=90)


def restore(rec):
    rec.frames=read_json(rec.root/"frames.json")
    rec.traces=read_traces(rec.root/"teacher_trajectories.jsonl")
    for frame in rec.frames:
        pose=frame["pose"]["position"]
        rec.visits[rec.grid.key(pose)]+=1
        rec.fusion.visit(pose)
        for item in frame["views"].values():
            depth=load_depth(relpath(rec.root,item["depth"]))
            rec.grid.observe(depth,item["camera"],pose,rec.cfg["mapping"]["max_depth_m"])
            rec.fusion.observe(depth,item["camera"],pose)
    for t in rec.traces:
        rec.fusion.motion(t["steps"])
        for a,b in zip(t["steps"],t["steps"][1:]):
            if b.get("action")=="move_forward" and not b.get("collided"):
                rec.grid.traverse(a["position"],b["position"])


def collect(args, cfg):
    root=Path(args.output).resolve()
    with locked(root):
        mapping=cfg["mapping"]
        mode=mapping.get("geometry_mode","sensor_legacy")
        if mode not in {"sensor_legacy","sensor_connected"}:
            raise ValueError("reference-assisted mapping modes are forbidden; use sensor_connected")
        active=mode=="sensor_connected"
        mapping={**mapping,"robot_clearance_m":cfg["sensors"]["radius_m"]+mapping["safety_margin_m"]}
        existing=(root/"capture.json").exists()
        if args.resume:
            if not existing or not active or read_json(root/"config.json")!=cfg:
                raise ValueError("resume requires an existing capture and identical active mapping config")
            if read_json(root/"capture.json").get("task_mapping_protocol")!="task_driven":
                raise ValueError("old exploration captures must be recollected with the task-driven protocol")
            split=read_json(root/"split.json")
        else:
            if existing:
                raise ValueError("capture already exists; use --resume for an additional mapping task")
            split=select(cfg)
            write_json(root/"split.json",split)
            write_json(root/"config.json",cfg)
        revisit=[]
        if args.revisit:
            if not args.resume:
                raise ValueError("--revisit requires --resume")
            revisit=read_json(args.revisit)["revisit_requests"]
        sensors={**cfg["sensors"],"panoramic":mapping.get("capture_panoramic",cfg["sensors"].get("panoramic",False))}
        teacher_cfg={**cfg["teacher"]}
        if args.teacher_max_calls is not None:
            if args.teacher_max_calls<=0:
                raise ValueError("teacher budget must be positive")
            teacher_cfg["max_calls_total"]=args.teacher_max_calls
        teacher=MappingTeacher("gpt",teacher_cfg,root) if args.teacher=="gpt" else None
        write_json(root/"mapping_prompt.json",{"system":MAPPING_PROMPT,"capture_sensors":sensors,
                   "geometry_validation":"RGB-D and executed motions only; true coverage unknown"})
        assets=scene(cfg); asset_identity=assets.identity()
        if args.resume and read_json(root/"capture.json")["scene_identity"]!=asset_identity:
            raise ValueError("cannot resume with different scene assets")
        with Habitat(assets.path,cfg["seed"],cfg["gpu"],sensors=sensors) as sim:
            rec=Recorder(root,sim,cfg)
            coverage=[]; serial=0; seen=[]
            if args.resume:
                restore(rec)
                coverage=read_json(root/"coverage_progress.json") if (root/"coverage_progress.json").exists() else []
                serial=max((int(p.stem.split("-")[-1]) for p in root.glob("action-*.json")),default=0)
                seen=read_json(root/"exploration_seen.json") if (root/"exploration_seen.json").exists() else []
            monitor=TaskMapMonitor(mapping,coverage,seen)
            coverage=monitor.history
            initial=rec.traces[0]["steps"][0]["position"] if rec.traces else split["mapping"][0]["start"]
            selection=read_json(root/"mapping_task_selection.json") if args.resume and (root/"mapping_task_selection.json").exists() else []
            if args.resume:
                validate_task_traces(rec.traces)
                if coverage and coverage[-1]["ready"] and not revisit:
                    print("Task-boundary geometry audit already ready; run whole-map review.",flush=True)
                    return
                if len(rec.traces)>=cfg["mapping_tasks"]:
                    raise ValueError("mapping task budget exhausted; report unresolved map, do not add exploration")


            def checkpoint():
                write_jsonl(root/"teacher_trajectories.jsonl",rec.traces)
                write_json(root/"frames.json",rec.frames)
                if active:
                    write_json(root/"coverage_progress.json",coverage)
                    write_json(root/"exploration_seen.json",sorted(monitor.seen))
                    write_json(root/"mapping_task_selection.json",selection)
                write_json(root/"capture.json",{"scene":cfg["scene"],"scene_identity":asset_identity,
                    "teacher":"GPT mapping Teacher" if teacher else "interactive Codex visual decisions",
                    "tasks":len(rec.traces),"frames":len(rec.frames),"views":sum(len(f["views"]) for f in rec.frames),
                    "mapping_geometry_validation":mapping.get("geometry_mode","sensor_legacy"),
                    "teacher_call_budget":teacher_cfg["max_calls_total"] if teacher else None,
                    "mapping_coverage_ready":coverage[-1]["ready"] if coverage else None,
                    "uses_reference_geometry":False,"true_coverage":None,
                    "task_mapping_protocol":"task_driven" if active else "legacy_task_only",
                    "mapping_task_budget":cfg["mapping_tasks"]})

            while len(rec.traces)<cfg["mapping_tasks"]:
                if active:
                    task,ranking=choose_mapping_task(split["mapping"],rec.traces,coverage[-1] if coverage else None,revisit)
                else:
                    task=split["mapping"][len(rec.traces)];ranking=[]
                if task is None: break
                ident=task["id"]
                selection.append({"selected_task":ident,"ranking":ranking})
                obs=sim.reset(task["start"],task["rotation"])
                pose=sim.pose()["position"]
                if not rec.traces: initial=pose
                rec.grid.traverse(pose,pose)
                rec.integrate(obs)
                rec.begin_task()
                decisions=[];terminal="decision_budget"
                task_budget=args.max_decisions if args.max_decisions is not None else (cfg["execution"]["max_actions"] if active else 14)
                error=None; pending_survey=None
                for index in range(task_budget):
                    if len(sim.steps)-1>=cfg["execution"]["max_actions"]:
                        terminal="action_budget"
                        break
                    # Survey the starting environment and regularly along the actual route,
                    # before asking GPT to choose its next navigation action.
                    current_survey=pending_survey;pending_survey=None
                    if active and rec.survey_due():
                        obs,current_survey=rec.survey(obs,ident,"start" if not rec.survey_history else "route_interval")
                    serial+=1
                    frame=rec.save(obs,ident,"decision")
                    options=rec.options()
                    image=root/f"view-{serial:03}.jpg"; grid_image=root/f"grid-{serial:03}.jpg"
                    preview(image,obs,options,sim.pose()["position"],task["instruction"])
                    observed_map_preview(rec,grid_image)
                    request={"seq":serial,"task":ident,"instruction":task["instruction"],
                             "phase":"TASK","frame":frame,"mosaic":image.name,"observed_map":grid_image.name,"pose":sim.pose(),
                             "views":list(panorama(obs)),"max_forward_steps_by_yaw":options,
                             "scan_yaws":rec.scan_options() if active else [],"prior":[d["choice"] for d in decisions[-6:]],
                             "mapping_context":rec.exploration_context(options),"revisit_requests":revisit,
                             "survey_available":active and rec.can_survey(),"route_survey":current_survey,
                             "survey_turn_actions":rec.survey_turns,
                             "remaining_action_budget":cfg["execution"]["max_actions"]-(len(sim.steps)-1),
                             "distance_since_last_survey_m":rec.survey_distance,
                             "sensor_frontier_audit":({k:v for k,v in coverage[-1].items() if k!="observed_evidence_digest"} if active and coverage else None)}
                    images=[image,grid_image]
                    if current_survey:
                        survey_image=root/f"survey-{serial:03}.jpg"
                        rec.survey_image(current_survey,survey_image);images.append(survey_image)
                        request["survey_image"]=survey_image.name
                    write_json(root/"request.json",{**request,"teacher_system":MAPPING_PROMPT})
                    print(f"Decision {serial} TASK {ident}: {options}",flush=True)
                    command=root/f"action-{serial:03}.json"
                    try:
                        if teacher:
                            choice=validate_action(teacher.json_request(MAPPING_PROMPT,request,images),request)
                            write_json(command,choice)
                        else:
                            while not command.is_file(): sleep(.15)
                            choice=validate_action(read_json(command),request)
                    except (TeacherError,ValueError,OSError,KeyError,TypeError) as exc:
                        error=exc;terminal="teacher_unresolved"
                        break
                    note={"frame":frame,"choice":choice,"phase":"TASK","route_survey":current_survey,"step_index":len(sim.steps)-1};decisions.append(note)
                    if choice.get("stop") or choice.get("end"):
                        terminal="teacher_stop" if choice.get("stop") else "teacher_unresolved"
                        break
                    if choice.get("survey"):
                        obs,pending_survey=rec.survey(obs,ident,"teacher_requested")
                        note["motion"]={"moves":0,"survey":pending_survey}
                    else:
                        obs,motion=rec.execute(choice["yaw"],choice["steps"],ident,obs)
                        note["motion"]=motion
                # This saves the last already obtained observation; no simulator action after STOP.
                rec.save(obs,ident,"task_end")
                trace={"episode_id":ident,"instruction":task["instruction"],"terminal":terminal,
                       "task_end_step":len(sim.steps)-1,"decisions":decisions,"steps":sim.steps,
                       "route_surveys":rec.survey_history,"survey_turn_actions":rec.survey_turns,
                       "distance_since_last_survey_m":rec.survey_distance}
                rec.traces.append(trace)
                if active:
                    audit=rec.coverage(initial,monitor,rec.traces)
                    print(f"After {len(rec.traces)} tasks: {audit['actionable_frontier_groups']} actionable frontiers; "
                          f"{audit['new_observed_cells']} new evidence states; ready={audit['ready']} (true coverage unknown)",flush=True)
                checkpoint()
                if error is not None: raise error
                print(f"Completed {ident}: {terminal} ({len(sim.steps)-1} capture actions)",flush=True)
                if active and audit["ready"]: break
            if active and not coverage[-1]["ready"]:
                print("Task budget exhausted with unresolved evidence; no complete map claimed.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-decisions", type=int, help="mapping task decision cap; official profile defaults to action budget")
    parser.add_argument("--teacher",choices=["interactive","gpt"],default="interactive")
    parser.add_argument("--teacher-max-calls",type=int,help="explicit total GPT-call cap, including existing ledger when resuming")
    parser.add_argument("--resume",action="store_true",help="select another unused genuine mapping task within the existing task budget")
    parser.add_argument("--revisit",help="whole-map review_status.json with known node revisits")
    args = parser.parse_args()
    if args.max_decisions is not None and args.max_decisions<=0:
        parser.error("--max-decisions must be positive")
    collect(args, read_json(args.config))


if __name__ == "__main__":
    main()
