"""Collect instructed traversals and active exploration with an interactive or GPT Teacher."""
import argparse
from collections import Counter, deque
from pathlib import Path
from time import sleep
from .geometry import Fusion
from .teacher_mapping import MAPPING_PROMPT, MappingTeacher, validate_action
from ..pipeline.teacher import TeacherError
from .coverage import ExplorationMonitor, exploration_count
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

    def coverage(self,start,monitor,decisions):
        return monitor.observe(self.fusion.finalize(),start,decisions)

    def scan_options(self):
        p=self.sim.pose()["position"]
        yaw=round(yaw_from_forward(self.sim.forward())/15)*15
        return [a for a in (15,-15,45,-45,90,-90) if not self.scans[(self.grid.key(p),(yaw+a)%360)]]

    def execute(self, angle, count, task_id, obs):
        start = self.sim.pose()["position"]
        forward = self.sim.forward()
        target_direction = heading_vector(yaw_from_forward(forward) + angle)
        turn = signed_turn(forward, target_direction)
        for _ in range(round(abs(turn) / MOVES["turn_left"])):
            if len(self.sim.steps)-1>=self.cfg["execution"]["max_actions"]:
                return obs,{"moves":0,"failure":"action_budget","start":start,"end":self.sim.pose()["position"]}
            obs = self.sim.step("turn_left" if turn > 0 else "turn_right")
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
            if self.sim.steps[-1]["collided"] or np.linalg.norm(np.subtract(after, before)) < .10:
                failure = "collision"
                break
            advanced += 1
            self.grid.traverse(before, after)
            self.fusion.motion([{"position":before},{"position":after,"action":"move_forward","collided":False}])
            self.integrate(obs)
            if advanced % 3 == 0:
                self.save(obs, task_id, "forward")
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
            split=read_json(root/"split.json")
        else:
            if existing:
                raise ValueError("capture already exists; use --resume for additional exploration")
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
            monitor=ExplorationMonitor(mapping,coverage,seen)
            coverage=monitor.history
            initial=split["mapping"][0]["start"]
            if args.resume:
                tasks=[next(t for t in split["mapping"] if t["id"]==rec.traces[-1]["episode_id"])]
            else:
                tasks=split["mapping"]

            def checkpoint():
                write_jsonl(root/"teacher_trajectories.jsonl",rec.traces)
                write_json(root/"frames.json",rec.frames)
                if active:
                    write_json(root/"coverage_progress.json",coverage)
                    write_json(root/"exploration_seen.json",sorted(monitor.seen))
                write_json(root/"capture.json",{"scene":cfg["scene"],"scene_identity":asset_identity,
                    "teacher":"GPT mapping Teacher" if teacher else "interactive Codex visual decisions",
                    "tasks":len(rec.traces),"frames":len(rec.frames),"views":sum(len(f["views"]) for f in rec.frames),
                    "mapping_geometry_validation":mapping.get("geometry_mode","sensor_legacy"),
                    "teacher_call_budget":teacher_cfg["max_calls_total"] if teacher else None,
                    "mapping_coverage_ready":coverage[-1]["ready"] if coverage else None,
                    "uses_reference_geometry":False,"true_coverage":None})

            for task in tasks:
                ident=task["id"]
                prior=rec.traces[-1] if args.resume else None
                base_steps=prior["steps"][:] if prior else []
                pose=base_steps[-1] if base_steps else {"position":task["start"],"rotation_xyzw":task["rotation"]}
                obs=sim.reset(pose["position"],pose["rotation_xyzw"])
                rec.grid.traverse(pose["position"],pose["position"])
                rec.integrate(obs)
                decisions=prior["decisions"] if prior else []
                def observed_decisions():
                    existing=rec.traces[:-1] if prior else rec.traces
                    return exploration_count(existing+[{'decisions':decisions}])
                def assess_now():
                    return rec.coverage(initial,monitor,observed_decisions())
                terminal=prior["terminal"] if prior else "decision_budget"
                task_end=prior["task_end_step"] if prior else None
                task_budget=args.max_decisions if args.max_decisions is not None else (cfg["execution"]["max_actions"] if active else 14)
                phases=[] if prior else [("TASK",task_budget)]
                if active: phases.append(("EXPLORE",mapping.get("exploration_decisions",80)))
                error=None
                for phase,budget in phases:
                    # Always obtain new evidence after the task; a previous stable snapshot alone is insufficient.
                    if active and phase=="EXPLORE":
                        assess_now()
                    for index in range(budget):
                        if len(sim.steps)-1>=cfg["execution"]["max_actions"]:
                            break
                        serial+=1
                        frame=rec.save(obs,ident,"decision")
                        options=rec.options()
                        image=root/f"view-{serial:03}.jpg"; grid_image=root/f"grid-{serial:03}.jpg"
                        preview(image,obs,options,sim.pose()["position"],task["instruction"] if phase=="TASK" else
                                "EXPLORE: cover connected unknown frontiers; do not change the task outcome.")
                        observed_map_preview(rec,grid_image)
                        request={"seq":serial,"task":ident,"instruction":task["instruction"] if phase=="TASK" else None,
                                 "phase":phase,"frame":frame,"mosaic":image.name,"observed_map":grid_image.name,"pose":sim.pose(),
                                 "views":list(panorama(obs)),"max_forward_steps_by_yaw":options,
                                 "scan_yaws":rec.scan_options() if active else [],"prior":[d["choice"] for d in decisions[-6:]],
                                 "mapping_context":rec.exploration_context(options),"revisit_requests":revisit,
                                 "sensor_frontier_audit":({k:v for k,v in coverage[-1].items() if k!="observed_evidence_digest"} if active and coverage else None)}
                        write_json(root/"request.json",{**request,"teacher_system":MAPPING_PROMPT})
                        print(f"Decision {serial} {phase} task {ident}: {options}",flush=True)
                        command=root/f"action-{serial:03}.json"
                        try:
                            if teacher:
                                choice=validate_action(teacher.json_request(MAPPING_PROMPT,request,[image,grid_image]),request)
                                write_json(command,choice)
                            else:
                                while not command.is_file(): sleep(.15)
                                choice=validate_action(read_json(command),request)
                        except (TeacherError,ValueError,OSError,KeyError,TypeError) as exc:
                            # Preserve expensive real observations if an API/budget/schema error interrupts exploration.
                            error=exc
                            if phase=="TASK": terminal="teacher_unresolved"
                            break
                        note={"frame":frame,"choice":choice,"phase":phase};decisions.append(note)
                        if choice.get("stop") or choice.get("end"):
                            if phase=="TASK": terminal="teacher_stop" if choice.get("stop") else "teacher_unresolved"
                            break
                        obs,motion=rec.execute(choice["yaw"],choice["steps"],ident,obs)
                        note["motion"]=motion
                        if active and phase=="EXPLORE" and (index+1)%mapping.get("exploration_stop",{}).get("check_every_decisions",5)==0:
                            rec.save(obs,ident,"coverage_checkpoint")
                            if assess_now()["ready"] and not revisit:
                                break
                    if phase=="TASK": task_end=len(sim.steps)-1
                    rec.save(obs,ident,"phase_end")
                    if error is not None: break
                trace={"episode_id":ident,"instruction":task["instruction"],"terminal":terminal,
                       "task_end_step":task_end,"decisions":decisions,
                       "steps":base_steps+sim.steps[1:] if prior else sim.steps,
                       "exploration_sessions":(prior.get("exploration_sessions",1)+1) if prior else int(active)}
                if prior: rec.traces[-1]=trace
                else: rec.traces.append(trace)
                checkpoint()
                if error is not None:
                    raise error
                if active:
                    audit=rec.coverage(initial,monitor,exploration_count(rec.traces))
                    print(f"Exploration after {len(rec.traces)} tasks: {audit['actionable_frontier_groups']} actionable frontiers; ready={audit['ready']} (true coverage unknown)",flush=True)
                checkpoint()
                if active and audit["ready"] and len(rec.traces)>=mapping.get("min_mapping_tasks",1): break
                print(f"Completed {ident}: {terminal} ({len(sim.steps)-1} capture actions)",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-decisions", type=int, help="mapping task decision cap; official profile defaults to action budget")
    parser.add_argument("--teacher",choices=["interactive","gpt"],default="interactive")
    parser.add_argument("--teacher-max-calls",type=int,help="explicit total GPT-call cap, including existing ledger when resuming")
    parser.add_argument("--resume",action="store_true",help="continue exploring from last actual pose, without consuming another task")
    parser.add_argument("--revisit",help="whole-map review_status.json with known node revisits")
    args = parser.parse_args()
    if args.max_decisions is not None and args.max_decisions<=0:
        parser.error("--max-decisions must be positive")
    collect(args, read_json(args.config))


if __name__ == "__main__":
    main()
