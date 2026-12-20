"""Collect RGB-D with the GPT mapping Teacher during fixed random tasks."""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
from time import perf_counter
from hashlib import blake2b
from pathlib import Path
from .geometry import LAYER_HEIGHT_M
from .elevation import GROUND_TOLERANCE_M, HEIGHT_QUANTUM_M, walked_transition
from .tread_spans import tread_step
from .stair_reports import entrances, near_entrance
from .multilevel import PASSAGE, elevation_forbidden, same_passage, connected_local_step
from .loop_guard import MappingLoopGuard, blocked_choice, return_indices
from .range_observations import EVIDENCE_PROTOCOL, make_fusion, capture_clouds, replay_clouds
from .frontier import (FrontierHistory, frontier_routes, known_routes,
                       navigation_targets, route_points, next_route_angle, elevation_frontier)
from .hazards import apply_marks, replay_detector_marks
from .black_void import footprint as black_void_footprint, replay_black_void
from . import geometry_repair
from .capture_profile import capture_sensors, image_tile
from .teacher_mapping import MappingTeacher, validate_action
from .agent_prompts import JOINT_PROMPT,build_joint_prompt
from .event_detector import EventDetector
from .map_point import map_projection,point_target,bind_point
from .evidence_retriever import memory_views
from .online_perception import OnlinePerception
from ..pipeline.teacher import TeacherError
from .exploration_goals import dispatch_rows,audit_history,policy as exploration_policy,POLICY_VERSION
from .coverage import TaskMapMonitor, validate_task_traces, assess, pose_floor, geometry_completion_reasons, prepared_candidate
from .task_selection import next_random_task
from .build import load_depth, read_traces
from .original_photos import OriginalPhotos, teacher_photo_evidence
from .original_photo_selection import select_original_first_window, persist_original_window
from ..semantic.coverage_acquisition import CoverageAcquisition
from ..semantic.adaptive_keyframes import AdaptiveCoverageAcquisition
from .fusion_checkpoint import VERSION as FUSION_VERSION, load_checkpoint, save_checkpoint, validate_aliases
from ..habitat import MOVES

import numpy as np
from PIL import Image, ImageDraw

from ..habitat import Habitat, heading_vector, signed_turn
from ..io import append_jsonl, read_json, write_json, relpath
from ..pipeline.cli import locked, scene, select, write_jsonl
from ..run_identity import capture_revisions, code_revision
from ..pipeline.planning import yaw_from_forward
from ..pipeline.world import Grid, clearance
from math import dist


def panorama(obs):
    return obs.get("views", {"front": obs})


def safe(grid, free, hit, a, b):
    # Check the swept footprint AND the front/back of the target disk.
    points=clearance(a,b,grid.radius_m)
    offsets=np.array([[np.cos(t)*grid.radius_m,0,np.sin(t)*grid.radius_m]
                      for t in np.linspace(0,2*np.pi,12,endpoint=False)])
    points=np.concatenate((points,np.asarray(b)+offsets))
    start=grid.key(a)
    initial=set(map(tuple,grid.keys(np.asarray(a)+offsets)))|{start}
    for point,key in zip(points,map(tuple,grid.keys(points))):
        if key in hit and key!=start:
            return False
        # We already physically occupy the starting footprint. It is not
        # evidence of support beyond that footprint or of a new safe center.
        if key not in initial and key not in free and grid.state(point)!="free":
            return False
    target=grid.key(b)
    return target==start or (target not in hit and (target in free or grid.state(b)=="free"))


class Recorder:
    def __init__(self, root, sim, cfg):
        self.root = root
        self.sim = sim
        self.cfg = cfg
        self.grid = Grid(cfg["mapping"]["cell_m"], LAYER_HEIGHT_M,
                         cfg["sensors"]["radius_m"] + cfg["mapping"]["safety_margin_m"])
        self.frames = []
        self.traces = []
        self.fresh = set(), set()
        self.failures = Counter()
        self.visits=Counter()
        self.scans=Counter()
        self.observed_views={}
        self.frontier_history=FrontierHistory(max_no_gain_attempts=cfg["mapping"].get("frontier",{}).get("max_no_gain_attempts",3))
        self.attempted_views=set()
        self.phase="TASK"
        self.post_scope="task_integrated"
        self.task_boundary=None
        self.survey_history=[]
        self.route_station_checks=[]
        self.survey_distance=0.
        self.survey_turns=0
        self.fusion=make_fusion(cfg)
        self.elevation_options={}
        self.fused_layers=[]
        self._capture_by_pose={}
        self.timings=Counter()
        self.timing_self=Counter()
        self._timing_stack=[]
        self.timing_counts=Counter()
        self.passage_search_counts=Counter()
        self._guard_veto={}
        self._hazard_keys={}
        self._last_survey_position=None
        self._checkpoint_hashes={}
        self.original_photos=None
        self.sparse_rgb = cfg["mapping"].get("coverage_acquisition",{}).get("strategy") == "h3_weighted_cover"
        self.photo_sampler=(AdaptiveCoverageAcquisition(cfg["mapping"]) if self.sparse_rgb
                            else CoverageAcquisition(cfg["mapping"]))
        self.sparse_rgb = self.sparse_rgb and self.photo_sampler.enabled
        self._photo_window=[]
        self.event_detector=None

    @contextmanager
    def timed(self,name):
        start=perf_counter()
        span=[name,0.0]
        self._timing_stack.append(span)
        try:
            yield
        finally:
            elapsed=perf_counter()-start
            self._timing_stack.pop()
            self.timings[name]+=elapsed
            self.timing_self[name]+=max(0.,elapsed-span[1])
            if self._timing_stack:self._timing_stack[-1][1]+=elapsed
            self.timing_counts[name]+=1
            if name=="elevation_passage_search" and hasattr(self.fusion,"_passage_index"):
                self.passage_search_counts.update(self.fusion._passage_index.last_stats)

    def timing_report(self):
        report={k:{"seconds":round(v,3),"self_seconds":round(self.timing_self[k],3),"calls":self.timing_counts[k]}
                for k,v in sorted(self.timings.items())}
        if "elevation_passage_search" in report:
            report["elevation_passage_search"]["work_counts"]=dict(self.passage_search_counts)
        return report

    def step(self,action):
        with self.timed("simulator_step_render"):
            return self.sim.step(action)

    def capture_signature(self,obs):
        # A reused frame must be the EXACT same pose and sensor evidence. No
        # spatial approximation, and newly detected obstacles cannot be skipped.
        h=blake2b(digest_size=16)
        def array(value):
            a=np.ascontiguousarray(value)
            h.update(str((a.shape,a.dtype)).encode()); h.update(a.tobytes())
        for name,item in panorama(obs).items():
            h.update(name.encode()); array(item["rgb"]); array(item["depth"])
        for cloud in obs.get("mapping_clouds",[]):
            h.update(cloud["source"].encode());array(cloud["origin"]);array(cloud["points"])
            if "depth" in cloud: array(cloud["depth"])
        return h.digest()

    def turn(self,obs,task_id,angle,event="turn"):
        """Keep native actions, integrate only the requested final view."""
        count=round(abs(angle)/MOVES["turn_left"])
        allowed=min(count,max(0,self.action_limit()-(len(self.sim.steps)-1)))
        capture_all=self.cfg["mapping"].get("capture_each_action",False)
        action="turn_left" if angle>0 else "turn_right"
        for i in range(allowed):
            capture=capture_all or i==allowed-1
            skip=getattr(self.sim,"step_without_observation",None)
            if not capture and skip is not None:
                with self.timed("simulator_step_render"):
                    skip(action)
                continue
            obs=self.step(action)
            if capture:
                self.integrate(obs)
                self.save(obs,task_id,event)
        return obs,allowed==count

    def integrate(self, obs):
        pose = self.sim.pose()
        for view,item in panorama(obs).items():
            self.remember_view(pose["position"],self.sim.camera(view),item["depth"])
        self.visits[self.grid.key(pose["position"])]+=1
        self.fusion.visit(pose["position"])

    def sync_grid(self):
        """Use exactly the same fused geometry for online motion and offline export."""
        free,hit=set(),set()
        with self.timed("map_finalize"):
            self.fused_layers=self.fusion.finalize(incremental=True)
        self._guard_veto.clear()
        self._hazard_keys.clear()
        for f in self.fused_layers:
            for mask,target in ((f.free,free),(f.blocked,hit)):
                coords=np.argwhere(mask)+f.origin
                target.update((int(x),f.id,int(z)) for x,z in coords)
        free-=hit
        # The old ray grid cannot override the fusion's support decision.
        self.grid.traversed.intersection_update(free)
        self.grid.cells={**{key:-5 for key in free},**{key:5 for key in hit}}
        self.fresh=free,hit

    def _archive_rgb(self, record, folder, name, rgb, role):
        if "rgb" in record:
            if role=="semantic_keyframe" or (role=="navigation_evidence" and record.get("rgb_role")=="raw_observation"):
                record["rgb_role"]=role
            return
        path=folder/f"{name}.jpg"
        with self.timed("rgb_write"):
            Image.fromarray(rgb).save(path,quality=91)
        record.update(rgb=str(path.relative_to(self.root)),rgb_role=role)

    def _navigation_rgb(self, views, obs, folder, event):
        # A later GPT decision may reuse an earlier transit pose. Promote
        # only its required evidence, without changing semantic selection.
        names=(list(views) if event in {"decision","decision_after_survey"}
               else ["front"] if event.startswith("survey_") or event in {"task_end","post_task_end"}
               else [])
        for name in names:
            if name in views:
                self._archive_rgb(views[name],folder,name,panorama(obs)[name]["rgb"],"navigation_evidence")

    def flush_semantic_photos(self):
        """Joint H3 acquisition: original photos first, complementary renders second."""
        if not self._photo_window:
            return
        window=self._photo_window
        candidates={}
        origins={}
        for frame,live in window:
            for name,item in live.items():
                key=(frame["id"],name)
                record=frame["views"][name]
                candidates[key]=(record["camera"],item["depth"],item["rgb"])
                origins[key]=frame
        decisions,originals=select_original_first_window(
            candidates,self.photo_sampler,self.original_photos,timed=self.timed)
        persist_original_window(origins,decisions,originals,self.original_photos)
        for frame,live in window:
            for name,item in live.items():
                decision=decisions[(frame["id"],name)]
                frame["semantic_acquisition"][name]=decision
                if not decision["selected"]:
                    continue
                record=frame["views"][name]
                folder=self.root/"observations"/frame["id"]
                self._archive_rgb(record,folder,name,item["rgb"],"semantic_keyframe")
        self._photo_window=[]

    def _flush_due(self,event):
        return (len(self._photo_window)>=self.photo_sampler.cfg.get("window_poses",10)
                or event in {"decision","decision_after_survey","task_end","post_task_end"})

    def capture_rgb_report(self):
        rows=[v for frame in self.frames if not frame.get("geometry_reused_from")
              for v in frame["views"].values()]
        roles=Counter(v["rgb_role"] for v in rows)
        originals={v["photo_id"] for frame in self.frames if not frame.get("geometry_reused_from")
                   for v in frame.get("original_views",{}).values()}
        return {"unique_sensor_views":len(rows),"archived_simulator_rgb_views":sum("rgb" in v for v in rows),
                "semantic_rgb_views":self.photo_sampler.report()["selected_views"] if self.photo_sampler.enabled else sum("rgb" in v for v in rows),
                "rgb_roles":dict(roles),"depth_only_views":roles["geometry_only"],
                "original_semantic_rgb_views":len(originals),
                "simulator_semantic_rgb_views":roles["semantic_keyframe"] if self.photo_sampler.enabled else sum("rgb" in v for v in rows)}

    def save(self, obs, episode, event):
        pose_record=self.sim.pose()
        signature=(episode,tuple(pose_record["position"]),tuple(pose_record["rotation_xyzw"]),
                   self.capture_signature(obs))
        # Exact duplicate current/return views carry no new evidence. Reuse only
        # within this episode and retain all action timestamps in sim.steps.
        existing=self._capture_by_pose.get(signature)
        if existing is not None:
            original=self.frames[int(existing[1:])]
            if self.sparse_rgb:
                self._navigation_rgb(original["views"],obs,self.root/"observations"/existing,event)
            if self.frames[-1]["id"]!=existing:
                original=self.frames[int(existing[1:])]
                ident=f"f{len(self.frames):05}"
                frame={**original,"id":ident,"event":event,"pose":pose_record,
                       "geometry_reused_from":existing}
                # The duplicate has no independent detector evidence.
                frame.pop("boundary_marks",None)
                frame.pop("black_void_regions",None)
                frame.pop("boundary_detector_signatures",None)
                self.frames.append(frame)
            else:
                ident=existing
            # A forward/collision can change verified links even if sensor
            # data exactly match a previous visit.
            if event in {"forward","collision"}: self.sync_grid()
            if self.sparse_rgb and self._flush_due(event):
                self.flush_semantic_photos()
            return ident
        ident = f"f{len(self.frames):05}"
        folder = self.root / "observations" / ident
        folder.mkdir(parents=True)
        views = {}
        live=panorama(obs)
        cameras={name:self.sim.camera(name) for name in live}
        track_goals=bool(self.frontier_history.current_ids)
        for view, item in live.items():
            depth = folder / f"{view}.npz"
            with self.timed("depth_write"):
                np.savez_compressed(depth, depth=item["depth"])
            camera=cameras[view]
            with self.timed("rgbd_fusion"):
                if track_goals:
                    receipt=self.fusion.observe(item["depth"],camera,pose_record["position"],capture_receipt=True)
                else:
                    self.fusion.observe(item["depth"],camera,pose_record["position"])
                    receipt=None
            if receipt is not None:
                for record in self.frontier_history.record_camera_observation(ident,view,camera,receipt,self.phase,
                        min_valid_fraction=self.cfg["mapping"].get("min_depth_fraction",.15)):
                    append_jsonl(self.root/"exploration_goals.jsonl",{"event":"native_camera_observation",**record})
            views[view] = {"depth": str(depth.relative_to(self.root)), "camera": camera}
            if not self.sparse_rgb:
                self._archive_rgb(views[view],folder,view,item["rgb"],"dense_observation")
            else:
                # Raw RGB is recoverable; H3 still owns semantic selection.
                self._archive_rgb(views[view],folder,view,item["rgb"],"raw_observation")
            self.remember_view(self.sim.pose()["position"],camera,item["depth"])
        if self.sparse_rgb:
            self._navigation_rgb(views,obs,folder,event)
        pose=self.sim.pose()["position"]
        self.fusion.visit(pose)
        with self.timed("range_fusion_and_write"):
            ranges=capture_clouds(self.fusion,obs.get("mapping_clouds",[]),folder,self.root,pose)
        frame={"id": ident, "episode_id": episode, "event": event, "pose": self.sim.pose(),
               "views": views,"range_observations":ranges}
        if self.sparse_rgb:
            # Shared dictionaries also keep exact-pose aliases consistent
            # when a later window admits the original observation.
            frame["semantic_acquisition"]={}
            frame["original_views"]={}
            frame["original_acquisition"]={}
            self._photo_window.append((frame,{name:{"rgb": np.array(item["rgb"],copy=True),
                                                   "depth": np.array(item["depth"],copy=True)}
                                               for name,item in live.items()}))
        elif self.photo_sampler.enabled:
            # Decide semantic acquisition from the live simulator/robot
            # sensors BEFORE looking up any official image or camera.
            with self.timed("coverage_semantic_acquisition"):
                frame["semantic_acquisition"]={}
                for view,item in panorama(obs).items():
                    decision=self.photo_sampler.select(views[view]["camera"],item["depth"],item["rgb"])
                    frame["semantic_acquisition"][view]=decision
        if self.original_photos is not None and not self.sparse_rgb:
            with self.timed("original_photo_matching"):
                real={}
                for view,item in panorama(obs).items():
                    acquisition=frame.get("semantic_acquisition",{}).get(view)
                    # Probes intentionally preserve simulator RGB so the audit
                    # measures the information that source-independent pruning lost.
                    if acquisition is not None and (not acquisition["selected"] or acquisition["reason"]=="coverage_probe"):
                        continue
                    record=self.original_photos.match(views[view]["camera"],item["depth"],novel_only=True)
                    if record is not None:
                        real[view]=record
                if real:
                    frame["original_views"]=real
        self.frames.append(frame)
        # Large visually unrecognizable scan holes are support boundaries
        # even without SAM/GPT water labels. Archive only supporting views.
        black={}
        with self.timed("black_void_detection"):
            for name,item in live.items():
                cells=black_void_footprint(item["rgb"],item["depth"],cameras[name],
                    pose_record["position"],self.fusion.cell,self.fusion.max_depth)
                if cells:
                    black[name]=cells
                    if self.sparse_rgb:
                        self._archive_rgb(views[name],folder,name,item["rgb"],"boundary_evidence")
            if black:
                frame["black_void_regions"]=black
                replay_black_void(self.fusion,frame,load_depth,self.root)
        self.sync_grid()
        if track_goals:
            for record in self.frontier_history.record_fused_changes(self.fused_layers,ident,self.phase):
                append_jsonl(self.root/"exploration_goals.jsonl",{"event":"fused_cell_change",**record})
        self._capture_by_pose[signature]=ident
        if self.sparse_rgb and self._flush_due(event):
            self.flush_semantic_photos()
        return ident

    def action_limit(self, phase=None):
        phase=phase or self.phase
        if phase=="POST_TASK" and self.post_scope=="global_completion":
            start=self.task_boundary if self.task_boundary is not None else len(self.sim.steps)-1
            return start+self.cfg["mapping"].get("post_task_exploration",{}).get("final_global_max_actions",500)
        return self.cfg["execution"]["max_actions"]

    def task_route(self):
        """Only the original task route defines context; mapping detours do not enlarge it."""
        steps=self.sim.steps if self.task_boundary is None else self.sim.steps[:self.task_boundary+1]
        return [r["position"] for r in steps]

    def frontier_catalog(self,frontiers):
        """Distance is advisory only; GPT decides room/corridor membership from evidence."""
        route=np.asarray(self.task_route())
        rows=[]
        for f in frontiers:
            key=self.grid.key(f["frontier_position"])
            distance=float(np.min(np.linalg.norm(route-np.asarray(f["approach_position"]),axis=1)))
            rows.append({**f,"floor_id":f.get("floor_id",int(key[1])),
                         "distance_to_original_task_route_m":round(distance,2)})
        tracked=self.frontier_history.update(rows)
        return [{**f,"map_label":f"F{i+1}"} for i,f in enumerate(tracked)]

    def hazard_guard(self,a,b,*,water_only=False):
        # Actual walked centers override stale visual hypotheses, but never
        # deliberately enter annotated non-walkable cells to test them.
        row=self.fusion.floor(a[1])
        ident=row["id"]
        blocked=self._hazard_keys.get(ident)
        if blocked is None:
            blocked=((row["collision"]-row["walk"]) |
                     (set(row["drop"])-set(row["floor"])-row["walk"]))
            layer=next((f for f in self.fused_layers if f.id==ident),None)
            if layer is not None:
                blocked.difference_update(layer.support_heights.keys()-row["collision"])
                blocked|={tuple(p) for p in np.argwhere(layer.support_boundary)+layer.origin}
            self._hazard_keys[ident]=blocked
        if not blocked and not self.fusion.hazards.votes.get(ident): return False
        swept=clearance(a,b,self.grid.radius_m)
        cells=set(map(tuple,np.floor(np.asarray(swept)[:,[0,2]]/self.fusion.cell).astype(int)))
        initial=set(map(tuple,np.floor(np.asarray(clearance(a,a,self.grid.radius_m))[:,[0,2]]/self.fusion.cell).astype(int)))
        target=tuple(np.floor(np.asarray(b)[[0,2]]/self.fusion.cell).astype(int))
        centers=set(map(tuple,np.floor(np.linspace(a,b,max(2,int(dist(a,b)/self.fusion.cell*3)+1))[:,[0,2]]/self.fusion.cell).astype(int)))
        swept_cells=(cells-initial)|centers|{target}
        if water_only:
            active=set().union(*(set(self.fusion.hazards.active_votes(ident,cat))
                                 for cat in ("water","swimming_pool")))
            return bool((swept_cells-set(row["walk"]))&active)
        return bool(swept_cells&blocked) or any(
            cell not in row["walk"] and self.fusion.hazards.blocks_cell(ident,cell)
            for cell in swept_cells)

    def elevated_step(self,a,b):
        """Observed steps/ramps may contradict a stale flat-floor obstacle vote."""
        source=self.grid.key(a)[1]
        forbidden=self._guard_veto.get(source)
        if forbidden is None:
            forbidden=elevation_forbidden(self.fusion,self.fused_layers,source)
            self._guard_veto[source]=forbidden
        layer=next((f for f in self.fused_layers if f.id==source),None)
        support=layer.support_heights.get(self.fusion.elevation.key(a)) if layer is not None else None
        origin=a if support is None else [a[0],support,a[2]]
        path=self.fusion.elevation.step(origin,b,forbidden)
        if path is not None:
            return path
        if layer is not None and layer.contains(layer.index(a),layer.walk):
            row=self.fusion.floor(a[1])
            def span_veto(p):
                # A calibrated level approach cannot clear a body hit. A
                # higher tread still needs explicit riser and headroom proof.
                key=self.fusion.elevation.key(p)
                if (support is not None and abs(p[1]-support)<=GROUND_TOLERANCE_M+1e-8
                        and (row["lidar_hit"][key] or row["hit"][key])):
                    return True
                return forbidden(p) or layer.contains(layer.index(p),layer.support_boundary)
            path=tread_step(self.fusion.elevation,a,b,span_veto,landing_y=support)
            if path is not None:
                return path
        path=walked_transition(self.fused_layers,a,b)
        if path is None:
            return None
        # Previously executed centres certify the swept body; still veto
        # hazards, new high returns and failed actions along its width.
        for p in path:
            for q in clearance(p,p+(np.asarray(b)-a)*.001,self.grid.radius_m):
                if forbidden(q) or self.fusion.elevation.obstructed(q,p[1],tolerance=.20):
                    return None
        return path

    def flat_supported(self,a,b):
        """Fast path only for live, already observed same-height ground."""
        layer=next((f for f in self.fused_layers if f.id==self.grid.key(a)[1]),None)
        if layer is None or self.grid.key(a)[1]!=self.grid.key(b)[1]:
            return False
        for p in np.linspace(a,b,4):
            key=layer.index(p)
            if not layer.contains(key,layer.free) or abs(layer.xyz(key)[1]-a[1])>.075:
                return False
        return True

    def forward_guard(self,a,b):
        # Do not run full swept 3-D tread search for every ordinary flat step.
        hazard=self.hazard_guard(a,b)
        if hazard and self.hazard_guard(a,b,water_only=True):
            return "hazard_guard"
        planar=not hazard and safe(self.grid,*self.fresh,a,b)
        if planar and self.flat_supported(a,b):
            return None
        # Real stairs can resolve stale planar/drop votes, but no measured
        # hazards, collisions or missing support are bypassed by this fallback.
        if self.elevated_step(a,b) is not None:
            return None
        return "hazard_guard" if hazard else None if planar else "depth_guard"

    def options(self):
        point = self.sim.pose()["position"]
        yaw = yaw_from_forward(self.sim.forward())
        options = {}
        self.elevation_options={}
        for angle in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            heading = heading_vector(yaw + angle)
            limit = 0
            for step in range(1, 11):
                target = (point + heading * (.25 * step)).tolist()
                if step==1 and not (self.flat_supported(point,target) and
                    not self.hazard_guard(point,target) and safe(self.grid,*self.fresh,point,target)):
                    transition=self.elevated_step(point,target)
                    if transition is not None:
                        endpoint=transition[-1].tolist()
                        row=next((r for r in self.fusion.floors if r["id"]==self.grid.key(endpoint)[1]),None)
                        key=tuple(np.floor(np.asarray(endpoint)[[0,2]]/self.fusion.cell).astype(int))
                        origin_y=float(transition[0][1])
                        rise=endpoint[1]-origin_y
                        if abs(rise)>GROUND_TOLERANCE_M+1e-8:
                            self.elevation_options[f"{angle:+d}"]={"position":endpoint,
                                "support_origin_y_m":origin_y, "rise_m":round(rise,3),
                                "unvisited":row is None or key not in row["walk"]}
                        limit=1
                        break  # measure again after the actual native step
                if self.hazard_guard(point,target) or not safe(self.grid, *self.fresh, point, target):
                    break
                limit = step
            if limit:
                options[f"{angle:+d}"] = limit
        return options

    def exploration_context(self, options, frontier_groups=()):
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
        # Candidate distances guide GPT but do not define semantic regional scope.
        targets={self.grid.key(f["approach_position"]) for f in frontier_groups}&costs.keys()
        # Local knowledge gaps are handled during TASK, not after STOP.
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
                if count==1 and orientation in self.elevation_options:
                    target=self.elevation_options[orientation]["position"]
                p=self.grid.key(target)
                gain=len({q for heading in (yaw+angle,yaw+angle+90,yaw+angle+180,yaw+angle-90)
                          for q in self.unknown_rays(target,heading)})
                distance=frontier_cost.get(p)
                rows.append({"yaw":angle,"steps":count,"frontier_gain_estimate":gain,
                             "visited_endpoint_count":self.visits[p],"frontier_distance_cells":distance,
                             "frontier_distance_reduction_cells":frontier_cost[start]-distance
                                 if distance is not None and start in frontier_cost else None})
        rows.sort(key=lambda r:(r["visited_endpoint_count"]>0,-r["frontier_gain_estimate"],
                                r["frontier_distance_cells"] if r["frontier_distance_cells"] is not None else 10**9))
        approaches=[]
        for f in frontier_groups:
            key=self.grid.key(f["approach_position"])
            if key in costs:
                approaches.append({**f,"estimated_known_path_distance_m":costs[key]*self.grid.cell_m})
        approaches.sort(key=lambda f:f["estimated_known_path_distance_m"])
        return {"known_free_cells":len(known),"occupied_cells":len(occupied),
                "known_path_frontier_approaches":approaches,
                "reachable_observed_frontier_cells":len(frontier),
                "current_frontier_distance_cells":frontier_cost.get(start),"candidates":rows}

    def coverage(self,start,monitor,traces):
        with self.timed("global_coverage_audit"):
            audit=monitor.observe(self.fused_layers,start,traces,fusion=self.fusion,
                                  previous_passages=self.frontier_history.records.values(),timed=self.timed)
        audit_history(audit,self.frontier_history)
        return audit

    @staticmethod
    def camera_yaw(camera):
        x,y,z,w=camera["rotation_xyzw"]
        axis=np.array([x,y,z]);forward=np.array([0.,0.,-1.])
        return yaw_from_forward(forward+2*np.cross(axis,np.cross(axis,forward)+w*forward))

    def remember_view(self,position,camera,depth):
        values=np.asarray(depth)
        valid=np.isfinite(values)&(values>.04)&(values<self.cfg["mapping"]["max_depth_m"])
        threshold=self.cfg["mapping"].get("min_depth_fraction",.15)
        heading=self.camera_yaw(camera)
        key=self.grid.key(position)
        # A no-return image is still a real acquisition. Do not burn actions
        # taking it again at the same pose; never turn it into free evidence.
        sector=(key,int(round(heading/15))%24)
        self.attempted_views.add(sector)
        if np.mean(valid)>=threshold:
            self.observed_views[sector]=list(position)
        # A real wide-FOV image already observes its side sectors. Do not
        # waste in-place turns merely to centre a direction already captured
        # with usable depth. Invalid/dropout strips remain eligible for review.
        if values.ndim==2 and camera.get("fx",0)>0:
            width=values.shape[1]
            for offset in (-30,30):
                cols=[camera.get("cx",(width-1)/2)-camera["fx"]*np.tan(np.radians(a))
                      for a in (offset-7.5,offset+7.5)]
                lo,hi=int(np.floor(min(cols))),int(np.ceil(max(cols)))+1
                if 0<=lo<hi<=width:
                    sector=(key,int(round((heading+offset)/15))%24)
                    self.attempted_views.add(sector)
                    if np.mean(valid[:,lo:hi])>=threshold:
                        self.observed_views[sector]=list(position)

    def already_observed(self,position,heading):
        key=self.grid.key(position); sector=int(round(heading/15))%24
        if (key,sector) in self.attempted_views: return True
        reuse=self.cfg["mapping"].get("route_survey",{}).get("viewpoint_reuse_m",.35)
        n=int(np.ceil(reuse/self.grid.cell_m))
        for dx in range(-n,n+1):
            for dz in range(-n,n+1):
                k=(key[0]+dx,key[1],key[2]+dz)
                for offset in (-1,0,1):
                    previous=self.observed_views.get((k,(sector+offset)%24))
                    if previous is not None and np.linalg.norm(np.subtract(position,previous))<=reuse and (
                            k==key or safe(self.grid,*self.fresh,position,previous)):
                        return True
        return False

    def unknown_rays(self,position,heading):
        """Estimate NEW view evidence; stop rays at observed occupied cells, never see through walls."""
        settings=self.cfg["mapping"].get("route_survey",{})
        stop=settings.get("candidate_range_m",3.)
        origin=np.asarray(position);unknown=[]
        for delta in (-30,-15,0,15,30):
            direction=heading_vector(heading+delta)
            distances=np.arange(max(.2,self.grid.cell_m*2),stop+self.grid.cell_m/2,self.grid.cell_m)
            keys=map(tuple,self.grid.keys(origin+distances[:,None]*direction))
            for key in keys:
                value=self.grid.cells.get(key,0)
                if key in self.fresh[1] or (value>0 and key not in self.grid.traversed): break
                if key not in self.grid.traversed and value==0:
                    unknown.append(key);break
        return unknown

    def scan_options(self):
        # Native directed inspection is available even when the unknown-ray
        # survey has no additional target at the current pose.
        p=self.sim.pose()["position"]
        yaw=round(yaw_from_forward(self.sim.forward())/15)*15
        remaining=self.action_limit()-(len(self.sim.steps)-1)
        angles=(15,-15,30,-30,45,-45,60,-60,90,-90,120,-120,150,-150,180)
        return [a for a in angles if abs(a)//15<=remaining
                and not self.scans[(self.grid.key(p),(yaw+a)%360)]]

    def begin_task(self):
        self._capture_by_pose.clear()
        self.phase="TASK"
        self.post_scope="task_integrated"
        self.task_boundary=None
        self.survey_history=[]
        self.route_station_checks=[]
        # Check the start before any translation, and every subsequent position.
        self.survey_distance=self.cfg["mapping"].get("route_survey",{}).get("interval_m",.25)
        self.survey_turns=0
        self._last_survey_position=None

    def survey_plan(self, phase=None):
        settings=self.cfg["mapping"].get("route_survey",{})
        if not settings.get("enabled"): return []
        phase=phase or self.phase
        limit=self.action_limit(phase)
        reserve=settings.get("reserve_navigation_actions",64) if phase=="TASK" else 0
        remaining=limit-(len(self.sim.steps)-1)-reserve
        if phase=="TASK":
            remaining=min(remaining,int(limit*settings.get("max_turn_fraction",.65))-self.survey_turns)
        if remaining<4: return []
        pose=self.sim.pose()["position"];heading=yaw_from_forward(self.sim.forward())
        rows=[]
        for yaw in (30,-30,60,-60,90,-90,120,-120,150,-150,180):
            cost=2*abs(yaw)//15
            if cost>remaining or self.already_observed(pose,heading+yaw): continue
            unknown=self.unknown_rays(pose,heading+yaw)
            if len(unknown)>=settings.get("min_unknown_rays",2):
                rows.append({"yaw":yaw,"unknown_ray_count":len(unknown),
                             "unknown_cells":len(set(unknown)),"round_trip_turn_actions":cost})
        rows.sort(key=lambda r:(-r["unknown_cells"],-r["unknown_ray_count"],r["round_trip_turn_actions"],abs(r["yaw"])))
        return rows

    def can_survey(self):
        return bool(self.survey_plan())

    def survey_due(self):
        if self.phase!="TASK":
            return False
        interval=self.cfg["mapping"].get("route_survey",{}).get("interval_m",.75)
        return (self._last_survey_position is None or self.survey_distance>=interval-1e-6) and bool(self.survey_plan())

    def check_route_station(self, obs, task_id, reason):
        """Fuse current evidence, inspect unseen directions before leaving a pose.

        Every forward action is preceded by a check at its actual pose. A
        remaining sensor gap is recorded, not declared free; occluded or
        budget-limited gaps can be revisited in the separate post-task pass.
        """
        if self.phase!="TASK": return obs,None
        step=len(self.sim.steps)-1
        if self.route_station_checks and self.route_station_checks[-1]["step_index"]==step:
            return obs,None
        if not self.frames or self.frames[-1]["episode_id"]!=task_id or self.frames[-1]["pose"]!=self.sim.pose():
            self.save(obs,task_id,"route_station")
        survey=None
        interval=self.cfg["mapping"].get("route_survey",{}).get("interval_m",.75)
        if self._last_survey_position is None or self.survey_distance>=interval-1e-6:
            if self.survey_due():
                obs,survey=self.survey(obs,task_id,reason)
            self._last_survey_position=self.sim.pose()["position"]
            self.survey_distance=0.
        pose=self.sim.pose()
        heading=yaw_from_forward(self.sim.forward())
        residual=[]
        for yaw in range(-150,181,30):
            rays=self.unknown_rays(pose["position"],heading+yaw)
            if rays:
                residual.append({"yaw":yaw,"unknown_ray_count":len(rays),
                                 "view_sampled_or_attempted":self.already_observed(pose["position"],heading+yaw)})
        threshold=self.cfg["mapping"].get("min_depth_fraction",.15)
        valid_views=[]
        for name,item in panorama(obs).items():
            d=np.asarray(item["depth"])
            if np.mean(np.isfinite(d)&(d>.04)&(d<self.cfg["mapping"]["max_depth_m"]))>=threshold:
                valid_views.append(name)
        remaining=self.survey_plan()
        # The ray sample is an evidence gap probe, not proof of complete
        # visibility. Retain unresolved rays even after all useful views.
        self.route_station_checks.append({"step_index":len(self.sim.steps)-1,
            "position":pose["position"],"frame":self.frames[-1]["id"],"reason":reason,
            "captured_views":list(panorama(obs)),"valid_depth_views":valid_views,
            "residual_unknown_directions":residual,"remaining_survey_yaws":[r["yaw"] for r in remaining],
            "status":"more_views_available" if remaining else "unresolved_evidence" if residual or len(valid_views)<len(panorama(obs)) else "no_sampled_visible_gap"})
        return obs,survey

    def survey(self, obs, task_id, reason, frontier_position=None):
        """Turn only toward evidence gaps, re-plan after each acquired direction, and restore heading."""
        plan=self.survey_plan()
        if not plan: raise ValueError("no useful survey direction or budget")
        pose=self.sim.pose();heading=yaw_from_forward(self.sim.forward())
        start_step=len(self.sim.steps)-1
        frames={"front":self.save(obs,task_id,"survey_front")}; targets=[]
        settings=self.cfg["mapping"]["route_survey"]
        for _ in range(1 if frontier_position is not None else settings.get("max_targets_per_station",3)):
            plan=self.survey_plan()
            if not plan: break
            if frontier_position is not None:
                turn=signed_turn(self.sim.forward(),np.subtract(frontier_position,pose["position"]))
                plan.sort(key=lambda r:(abs((r["yaw"]-turn+180)%360-180),-r["unknown_cells"]))
            target=plan[0];yaw=target["yaw"];n=abs(yaw)//15
            label=f"yaw_{yaw:+d}"
            self.attempted_views.add((self.grid.key(pose["position"]),int(round((heading+yaw)/15))%24))
            obs,done=self.turn(obs,task_id,yaw,"survey_"+label)
            if not done: break
            frames[label]=self.frames[-1]["id"]
            obs,done=self.turn(obs,task_id,-yaw,"survey_return")
            if not done: break
            self.survey_turns+=2*n
            targets.append(target)
        self.survey_distance=0.
        if not targets: return obs,None
        row={"reason":reason,"phase":self.phase,"pose":pose,"start_step":start_step,
             "end_step":len(self.sim.steps)-1,"frames":frames,"targets":targets}
        self.survey_history.append(row)
        return obs,row

    def deferred_images(self, rows, serial):
        """Real earlier observations of deferred frontiers, never a fabricated map."""
        refs={r["evidence_ref"]:r["id"] for r in rows if r.get("evidence_ref")}
        frames={f["id"]:f for f in self.frames}
        items=[]
        for ref,ident in refs.items():
            frame,view=ref.split(":",1)
            if frame in frames and view in frames[frame]["views"]:
                items.append((ref,ident,frames[frame]["views"][view]["rgb"]))
        images=[]
        tile=image_tile(self.cfg)
        columns=2 if tile>224 else 4
        batch=4 if tile>224 else 12
        stride=tile+24
        for offset in range(0,len(items),batch):
            chunk=items[offset:offset+batch]
            canvas=Image.new("RGB",(columns*tile,((len(chunk)+columns-1)//columns)*stride),"#141820")
            draw=ImageDraw.Draw(canvas)
            for i,(ref,ident,name) in enumerate(chunk):
                x=(i%columns)*tile;y=(i//columns)*stride
                with Image.open(self.root/name) as original:
                    pic=original.convert("RGB");pic.thumbnail((tile,tile))
                    canvas.paste(pic,(x+(tile-pic.width)//2,y))
                draw.text((x+2,y+tile+1),ref+" "+ident[:20],fill="white")
            path=self.root/f"global-deferred-{serial:03}-{offset//batch:02}.jpg"
            canvas.save(path,quality=88);images.append(path)
        return images

    def survey_image(self, row, path):
        # Images are real front-camera captures before and during the rotation.
        tile=image_tile(self.cfg); stride=tile+30
        rows=max(1,(len(row["frames"])+1)//2)
        canvas=Image.new("RGB",(2*tile,rows*stride),"#141820");draw=ImageDraw.Draw(canvas)
        for i,(name,ident) in enumerate(row["frames"].items()):
            frame=next(f for f in reversed(self.frames) if f["id"]==ident)
            x=i%2*tile;y=i//2*stride
            with Image.open(self.root/frame["views"]["front"]["rgb"]) as original:
                pic=original.convert("RGB");pic.thumbnail((tile,tile))
                canvas.paste(pic,(x+(tile-pic.width)//2,y))
            draw.text((x+5,y+tile+2),name.upper()+" | actual "+ident+":front",fill="white")
        canvas.save(path,quality=90)

    def execute(self, angle, count, task_id, obs):
        start = self.sim.pose()["position"]
        survey_begin=len(self.survey_history)
        forward = self.sim.forward()
        target_direction = heading_vector(yaw_from_forward(forward) + angle)
        turn = signed_turn(forward, target_direction)
        if count==0:
            # Start and destination headings both count for explicit looks;
            # prohibit immediate left/right ping-pong without a new viewpoint.
            self.scans[(self.grid.key(start),round(yaw_from_forward(forward)/15)*15%360)]+=1
        obs,done=self.turn(obs,task_id,turn)
        if not done:
            return obs,{"moves":0,"failure":"action_budget","start":start,"end":self.sim.pose()["position"]}
        self.integrate(obs)
        if count==0:
            self.scans[(self.grid.key(start),round(yaw_from_forward(self.sim.forward())/15)*15%360)]+=1
        advanced = 0
        failure = None
        for _ in range(count):
            obs,_=self.check_route_station(obs,task_id,"before_forward")
            if len(self.sim.steps)-1>=self.action_limit():
                failure="action_budget"
                break
            before = self.sim.pose()["position"]
            target = (before + self.sim.forward() * .25).tolist()
            with self.timed("forward_guard"):
                failure=self.forward_guard(before,target)
            if failure:
                break
            obs = self.step("move_forward")
            after = self.sim.pose()["position"]
            self.fusion.motion(self.sim.steps[-2:])
            self.survey_distance+=float(np.linalg.norm(np.subtract(after,before)))
            if self.sim.steps[-1]["collided"] or np.linalg.norm(np.subtract(after, before)) < .10:
                failure = "collision"
                self.integrate(obs)
                self.save(obs,task_id,"collision")
                obs,_=self.check_route_station(obs,task_id,"after_collision")
                break
            advanced += 1
            self.grid.traverse(before, after)
            self.integrate(obs)
            self.save(obs, task_id, "forward")
            obs,_=self.check_route_station(obs,task_id,"after_forward")
            if advanced<count and self.phase=="TASK" and self.event_detector and self.event_detector.due(
                    position=self.sim.pose()["position"],heading=yaw_from_forward(self.sim.forward()),now=perf_counter()):
                failure="cognition_due";break
        # A cognition event yields control only at a guarded native step boundary.
        return obs, {"moves": advanced, "failure": failure, "start": start, "end": self.sim.pose()["position"],
                     "surveys":self.survey_history[survey_begin:]}


    def route_cognition_signals(self,target):
        """A measured new observation of the current goal can invalidate its plan."""
        gid=target.get("goal_id")
        if not gid:return ()
        return tuple(("GOAL_MEASURED_CHANGE",r["observation_id"]) for r in self.frontier_history.observation_receipts.values()
                     if r.get("goal_id")==gid and r.get("source")=="fused_cell_change_audit"
                     and r.get("frame")==self.frames[-1]["id"])

    def navigate_to(self, target, task_id, obs, *, exploration_locked=False, observe_after_m=None):
        """Reuse a world-coordinate route; every native step has a live guard.

        Replan only when a route is invalidated, tracking is lost, or final
        arrival needs confirmation. No reference map or simulator pathfinder.
        """
        start=self.sim.pose()["position"]
        begin=len(self.sim.steps)-1
        goal=np.asarray(target["position"])
        moves=0; replans=0; survey_begin=len(self.survey_history); failures=0; seen=set()
        travelled_m=0.0
        observation_pause=False
        route_positions=deque(maxlen=64)
        failure=None; arrived=False; path=None; cursor=0
        while True:
            obs,_=self.check_route_station(obs,task_id,"waypoint_route")
            current=np.asarray(self.sim.pose()["position"])
            # The latest capture has already synchronized the entire live
            # safety raster. Never finalize again just to read the same map.
            # The approach may be a quantized tread top. Keep the same-band
            # and connected route checks below, with half a voxel of rounding.
            near_goal=(np.linalg.norm((current-goal)[[0,2]])<=.22 and
                       abs(current[1]-goal[1])<=LAYER_HEIGHT_M/2+HEIGHT_QUANTUM_M/2)
            if path is not None:
                # Raster origins can grow while mapping, so validate world
                # points against the latest layer, not stale array indices.
                by_id={f.id:f for f in self.fused_layers}
                blocked={f.id:f.blocked for f in self.fused_layers}
                for fid,q in path[cursor:]:
                    floor=by_id.get(fid)
                    if floor is None:
                        path=None;break
                    ij=floor.index(q)
                    if (not (floor.contains(ij) or floor.contains(ij,floor.walk))
                        or floor.contains(ij,blocked[fid])
                        or abs(floor.xyz(ij)[1]-q[1])>.075):
                        path=None;break
            if path is None or near_goal:
                with self.timed("route_replan"):
                    layers=[prepared_candidate(f,self.fusion.safety,fusion=self.fusion)[0]["candidate"][0]
                            for f in self.fused_layers]
                    dest=next((f for f in layers if f.id==target["floor_id"]),None)
                    at=pose_floor(layers,current)
                    if (dest is None or not dest.contains(dest.index(goal)) or
                        abs(dest.xyz(dest.index(goal))[1]-goal[1])>.24):
                        failure="route_unreachable";break
                    key=(dest.id,dest.index(goal))
                    costs,parents=known_routes(layers,current,key)
                    if key not in costs:
                        failure="route_unreachable";break
                    if at is not None and at.id==dest.id and costs[key]<=.26 and near_goal:
                        arrived=True;break
                    path=route_points(layers,parents,key);cursor=0;replans+=1
            if len(self.sim.steps)-1>=self.action_limit():
                failure="action_budget";break
            # Progress only along the short route prefix; do not shortcut a
            # corner or jump to a later overlapping corridor/floor.
            nearby=range(cursor,min(len(path),cursor+9))
            nearest=min(nearby,key=lambda i:dist(current,path[i][1]))
            if dist(current,path[nearest][1])>.32:
                path=None;failures+=1
                if failures>=3: failure="route_tracking_lost";break
                continue
            cursor=nearest
            first=cursor if dist(current,path[cursor][1])>.06 else cursor+1
            remaining=[(path[cursor][0],current.tolist())]+path[first:]
            def permitted(a,b):
                return self.forward_guard(a,b) is None
            with self.timed("route_tracking"):
                angle=next_route_angle(current,self.sim.forward(),remaining,permitted)
            if angle is None:
                path=None;failures+=1
                if failures>=3: failure="route_blocked";break
                continue
            signature=(tuple(np.round(current,2)),round(float(yaw_from_forward(self.sim.forward())),1),angle)
            route_positions.append(list(current))
            if signature in seen or len(return_indices(list(route_positions)))>=3:
                failure="route_stalled";break
            seen.add(signature)
            obs,segment=self.execute(angle,1,task_id,obs)
            moves+=segment["moves"]
            if segment["failure"]:
                failures+=1;path=None
                if segment["failure"]=="action_budget" or failures>=3:
                    failure=segment["failure"];break
            else:
                failures=0
            after=np.asarray(self.sim.pose()["position"])
            travelled_m += float(np.linalg.norm((after-current)[[0,2]]))
            # Yield a successful intermediate observation, never a route failure.
            # Let normal arrival validation win at the destination.
            if (observe_after_m is not None and travelled_m >= observe_after_m
                    and not segment["failure"] and not exploration_locked
                    and np.linalg.norm((after-goal)[[0,2]]) > .22):
                observation_pause=True
                break
            # Continue an approved destination across ordinary movement/time.
            # Yield only for new high-level evidence or native failure; safety
            # checks above still execute for every step.
            if not exploration_locked and self.phase=="TASK" and self.event_detector and moves and self.event_detector.due(
                    position=after,heading=yaw_from_forward(self.sim.forward()),now=perf_counter(),
                    approved_route=True,signals=self.route_cognition_signals(target)) and (
                    np.linalg.norm((after-goal)[[0,2]])>.22 or abs(after[1]-goal[1])>LAYER_HEIGHT_M/2+HEIGHT_QUANTUM_M/2):
                failure="cognition_due";break
        return obs,{"moves":moves,"failure":failure,"start":start,"end":self.sim.pose()["position"],
                    "target_id":target["id"],"target_position":goal.tolist(),"target_floor_id":target["floor_id"],
                    "known_path_distance_m":target.get("known_path_distance_m"),
                    "observation_pause":observation_pause,"observe_after_m":observe_after_m,
                    "travelled_m":round(travelled_m,3),
                    "arrived":arrived,"exploration_locked":exploration_locked,"replans":replans,"actions":len(self.sim.steps)-1-begin,
                    "surveys":self.survey_history[survey_begin:]}


def preview(path, obs, options, position, instruction):
    # Preserve native RGB pixels; never downsample a 648-pixel view into
    # the historical 224/330-pixel tile. Direction order is unchanged.
    views=list(panorama(obs).items())
    tile_w=max(item["rgb"].shape[1] for _,item in views)
    tile_h=max(item["rgb"].shape[0] for _,item in views)
    columns=1 if len(views)==1 else 2
    stride=tile_h+20
    rows=(len(views)+columns-1)//columns
    width=max(680,columns*tile_w)
    footer=rows*stride
    canvas=Image.new("RGB",(width,footer+75),"#141820")
    draw=ImageDraw.Draw(canvas)
    for i,(name,item) in enumerate(views):
        x=i%columns*tile_w;y=i//columns*stride
        picture=Image.fromarray(item["rgb"])
        canvas.paste(picture,(x+(tile_w-picture.width)//2,y+20))
        draw.text((x+3,y+2),name.upper(),fill="white")
    draw.text((8,footer+6),"Steps (0.25m) by relative yaw (+ left): "+str(options),fill="white")
    draw.text((8,footer+26),str([round(p,2) for p in position])+"   "+instruction[:105],fill="white")
    draw.text((8,footer+46),instruction[105:220],fill="white")
    canvas.save(path,quality=95)


def observed_map_preview(rec, path, catalog=(), floors=(), waypoints=(), repairs=(), cuts=None, *, state=None, room_labels=None, projection=None):
    """Use only acquired live sensor evidence; never render reference-only cells."""
    at=rec.grid.key(rec.sim.pose()["position"]); y=at[1]
    floor=next((f for f in floors if f.id==y),None)
    if floor is None:
        cells={p:v for p,v in rec.grid.cells.items() if p[1]==y}
        cells.update({p:-5 for p in rec.grid.traversed if p[1]==y})
    else:
        cells={(int(x+floor.origin[0]),y,int(z+floor.origin[1])):v
               for mask,v in ((floor.nav,-5),(floor.blocked,1))
               for x,z in np.argwhere(mask)}
    cells.setdefault(at,-5)
    landmarks=[rec.grid.key(f["frontier_position"]) for f in catalog]
    extent=set(cells)|{p for p in landmarks if p[1]==y}
    lo=min(p[0] for p in extent)-3,min(p[2] for p in extent)-3
    hi=max(p[0] for p in extent)+4,max(p[2] for p in extent)+4
    scale=max(2,min(9,800//max(hi[0]-lo[0],hi[1]-lo[1])))
    image=Image.new("RGB",((hi[0]-lo[0])*scale,(hi[1]-lo[1])*scale+28),"#d8dce3")
    draw=ImageDraw.Draw(image)
    for (x,_,z),v in cells.items():
        a,b=(x-lo[0])*scale,(z-lo[1])*scale
        color="#70bba2" if v<0 else "#39424b" if v>0 else "#d8dce3"
        draw.rectangle((a,b,a+scale-1,b+scale-1),fill=color)
    from .semantic_cuts import overlay
    from .semantic_cuts import room_markers, draw_room_markers
    markers=room_markers(floor,state) if floor is not None and state and room_labels is not None else {}
    membership={}
    boundaries=overlay(floor,cuts or {},draw,scale,lo,image.size,anchors=markers,membership=membership) if floor is not None else {}
    def pixel(position):
        x,_,z=rec.grid.key(position)
        return ((x-lo[0]+.5)*scale,(z-lo[1]+.5)*scale)
    if projection is not None and floor is not None:
        projection.update(map_projection(y,lo,scale,image.size,pixel(rec.sim.pose()["position"])))
        # Past stations with usable depth are evidence of a visit only.
        for x,layer,z in {key for key,sector in rec.observed_views}:
            if layer==y:
                u,v=(x-lo[0]+.5)*scale,(z-lo[1]+.5)*scale
                draw.ellipse((u-1,v-1,u+1,v+1),fill="#00665c")
    for a,b in zip(rec.task_route(),rec.task_route()[1:]):
        if rec.grid.key(a)[1]==y==rec.grid.key(b)[1]:
            draw.line([pixel(a),pixel(b)],fill="#efad22",width=max(2,scale//2))
    if floor is not None and state and room_labels is not None:
        for tag,(rid,name,anchor) in markers.items():
            u,v=(np.asarray(anchor)+floor.origin-lo+.5)*scale
            marker=room_labels[tag]=dict(region_id=rid,category=name,point=[round(float(u/image.width),5),round(float(v/image.height),5)])
            if tag in membership:
                marker["area"]=membership[tag]
            elif not boundaries:
                marker["area"]=0
        reserved = [(u-5,v-10,u+28,v+7) for u,v in
                    [pixel(t["position"]) for t in waypoints if t["floor_id"]==y]]
        u,v=pixel(rec.sim.pose()["position"])
        reserved.append((u-7,v-7,u+7,v+7))
        draw_room_markers(image,floor,markers,scale,lo,reserved)
    for f in catalog:
        if f.get("floor_id",rec.grid.key(f["frontier_position"])[1])!=y: continue
        u,v=pixel(f["frontier_position"])
        draw.ellipse((u-3,v-3,u+3,v+3),fill="#8814ad")
        draw.text((u+4,v-9),f["map_label"],fill="#5c087d",stroke_width=1,stroke_fill="white")
    for target in waypoints:
        if target["floor_id"]!=y: continue
        u,v=pixel(target["position"])
        draw.ellipse((u-3,v-3,u+3,v+3),fill="#1b55b8")
        if target["kind"]=="waypoint":
            draw.text((u+4,v-9),target["id"],fill="#1b55b8",stroke_width=1,stroke_fill="white")
        else:
            frontier=next(f for f in catalog if f["id"]==target["frontier_id"])
            draw.line([(u,v),pixel(frontier["frontier_position"])],fill="#1b55b8",width=1)
    for repair in repairs:
        if repair["floor_id"]!=y: continue
        for x,z in repair["cells"]:
            u,v=(x-lo[0])*scale,(z-lo[1])*scale
            draw.rectangle((u,v,u+scale-1,v+scale-1),outline="#ef8c21",width=max(1,scale//3))
        u,v=pixel(repair["position"])
        draw.text((u+4,v-12),repair["id"],fill="#a75100",stroke_width=1,stroke_fill="white")
    a,b=(at[0]-lo[0]+.5)*scale,(at[2]-lo[1]+.5)*scale
    draw.ellipse((a-4,b-4,a+4,b+4),fill="#d52b31")
    fx,_,fz=rec.sim.forward();draw.line((a,b,a+fx*scale*4,b+fz*scale*4),fill="#b82024",width=2)
    draw.text((2,2),f"Height layer {y} | y={rec.sim.pose()['position'][1]:.2f} m",fill="#17212a",stroke_width=1,stroke_fill="white")
    draw.text((2,image.height-22),"colors=areas  teal=visited  dark=blocked  gray=unknown  F=frontier  P=waypoint",fill="#17212a")
    image.save(path,quality=90)
    return boundaries


def restore(rec, scene_identity=None):
    rec.frames=read_json(rec.root/"frames.json")
    rec.traces=read_traces(rec.root/"teacher_trajectories.jsonl")
    validate_aliases(rec.frames)
    if (rec.root/"frontier_history.json").exists():
        rec.frontier_history=FrontierHistory(read_json(rec.root/"frontier_history.json"),
            max_no_gain_attempts=rec.cfg["mapping"].get("frontier",{}).get("max_no_gain_attempts",3))
    with rec.timed("resume_checkpoint_validation"):
        saved=(load_checkpoint(rec.root,rec.cfg,scene_identity,rec.frames)
               if scene_identity is not None else None)
    if saved is not None:
        rec.fusion=saved
    replay=saved is None
    print("Restoring capture from recorded RGB-D" if replay else
          "Restoring capture from validated fusion checkpoint",flush=True)
    for frame in rec.frames:
        pose=frame["pose"]["position"]
        rec.visits[rec.grid.key(pose)]+=1
        integrate=replay and not frame.get("geometry_reused_from")
        if replay:
            rec.fusion.visit(pose)
        for item in frame["views"].values():
            depth=load_depth(relpath(rec.root,item["depth"]))
            if integrate:
                rec.fusion.observe(depth,item["camera"],pose)
            rec.remember_view(pose,item["camera"],depth)
        if integrate:
            replay_clouds(rec.fusion,frame,rec.root)
            replay_black_void(rec.fusion,frame,load_depth,rec.root)
            replay_detector_marks(rec.fusion,frame,load_depth,rec.root)
    indexed={frame["id"]:frame for frame in rec.frames}
    for t in rec.traces:
        for decision in t["decisions"]:
            if replay:
                apply_marks(rec.fusion,indexed,decision,load_depth,rec.root)
                geometry_repair.replay_decision(rec.fusion,decision,indexed)
            choice=decision["choice"]; motion=decision.get("motion",{})
            if choice.get("steps")==0 and "yaw" in choice and not motion.get("failure"):
                start=t["steps"][decision["step_index"]]
                for offset in (0,choice["yaw"]):
                    yaw=round((rec.camera_yaw(start)+offset)/15)*15%360
                    rec.scans[(rec.grid.key(start["position"]),yaw)]+=1
        if replay:
            rec.fusion.motion(t["steps"])
        for survey in t.get("route_surveys",[]):
            p=survey["pose"]["position"]
            yaw=rec.camera_yaw(survey["pose"])
            for target in survey.get("targets",[]):
                rec.attempted_views.add((rec.grid.key(p),int(round((yaw+target["yaw"])/15))%24))
        for a,b in zip(t["steps"],t["steps"][1:]):
            if b.get("action")=="move_forward" and not b.get("collided") and .10<=dist(a["position"],b["position"])<=.50:
                rec.grid.traverse(a["position"],b["position"])
    rec.sync_grid()


def interrupted_phase(trace):
    if trace["terminal"]=="teacher_error":
        return "TASK"
    if trace["post_task"]["termination"]=="teacher_error":
        return "POST_TASK"
    return None


def collect(args, cfg):
    root=Path(args.output).resolve()
    continuing=getattr(args,"continue_global",False)
    tasks_only=getattr(args,"tasks_only",False)
    if tasks_only and continuing:
        raise ValueError("task-only capture cannot continue global exploration")
    if continuing and not args.resume:
        raise ValueError("global continuation requires --resume")
    revision=code_revision()
    revisions=[revision]
    acquisition_options={"teacher_max_calls":getattr(args,"teacher_max_calls",None),
                         "max_decisions":getattr(args,"max_decisions",None),
                         "no_detector":bool(getattr(args,"no_detector",False))}
    with locked(root):
        mapping=cfg["mapping"]
        exploration_policy(mapping)
        if "gpt_exploration" in mapping or "automatic_frontier" in mapping:
            raise ValueError("obsolete frontier strategy settings; use the current native goal configuration")
        if mapping.get("geometry_mode")!="sensor_connected" or cfg.get("protocol")!="r2r_ce_official_v1-3":
            raise ValueError("only the official sensor-connected mapping protocol is supported")
        mapping={**mapping,"robot_clearance_m":cfg["sensors"]["radius_m"]+mapping["safety_margin_m"],
                 "mapping_task_budget":cfg["mapping_tasks"]}
        existing=(root/"capture.json").exists()
        if args.resume:
            if not existing:
                raise ValueError("resume requires an existing capture")
            saved_meta=read_json(root/"capture.json")
            revisions=capture_revisions(saved_meta)
            if revisions[-1]!=revision:
                revisions.append(revision)
            if saved_meta.get("exploration_policy_version")!=POLICY_VERSION:
                raise ValueError("capture uses another observation policy; start a new run")
            if read_json(root/"config.json")!=cfg or saved_meta.get("acquisition_options")!=acquisition_options:
                raise ValueError("resume requires an existing capture and identical active mapping config and acquisition options")
            if (read_json(root/"capture.json").get("task_mapping_protocol")!="task_integrated_semantic_then_global_v3"
                    or read_json(root/"capture.json").get("mapping_evidence_protocol")!=EVIDENCE_PROTOCOL):
                raise ValueError("old captures must be recollected with the random-task adaptive mapping protocol")
            split=read_json(root/"split.json")
            if split!=select(cfg):
                raise ValueError("stored random task manifest differs from the original fixed sample")
        else:
            if existing:
                raise ValueError("capture already exists; use --resume for an additional mapping task")
            split=select(cfg)
            write_json(root/"split.json",split)
            write_json(root/"config.json",cfg)
        revisit=[]
        if getattr(args,"revisit",None):
            if not args.resume:
                raise ValueError("--revisit requires --resume")
            revisit=read_json(args.revisit)["revisit_requests"]
        sensors=capture_sensors(cfg)
        teacher_cfg={**cfg["teacher"]}
        teacher_cfg["codex_reasoning_effort"]=cfg.get("codex_reviewer",{}).get("reasoning_effort","medium")
        supplement_enabled=bool((teacher_cfg.get("mapping_supplement") or {}).get("model"))
        if args.teacher_max_calls is not None:
            if args.teacher_max_calls<=0:
                raise ValueError("teacher budget must be positive")
            teacher_cfg["max_calls_total"]=args.teacher_max_calls
        teacher=MappingTeacher("gpt",teacher_cfg,root)
        from .map_agent import MapAgent,active_agent
        from .map_agent_models import MapAgentPhase
        agent=active_agent() or MapAgent.open(root,cfg,EVIDENCE_PROTOCOL)
        write_json(root/"mapping_prompt.json",{"system":JOINT_PROMPT,"capture_sensors":sensors,
                   "geometry_validation":"RGB-D, measured range packets and executed motions only; true coverage unknown"})
        assets=scene(cfg); asset_identity=assets.identity()
        if args.resume and read_json(root/"capture.json")["scene_identity"]!=asset_identity:
            raise ValueError("cannot resume with different scene assets")
        with Habitat(assets.path,cfg["seed"],cfg["gpu"],sensors=sensors) as sim, OnlinePerception(cfg,root,agent.store,disabled=getattr(args,"no_detector",False) or not agent.room_policy["online_perception"]) as perception:
            agent.online_perception=perception
            rec=Recorder(root,sim,cfg)
            rec.original_photos=OriginalPhotos(mapping,assets.path,root)
            coverage=[]; serial=0; seen=[]
            if args.resume:
                restore(rec, asset_identity)
                # Do not reuse a task-time candidate whose frame was never committed
                # to the capture checkpoint (e.g. process crash mid-task).
                committed={f"{f['id']}:{v}" for f in rec.frames for v in f["views"]}
                admitted={v["ref"] for row in agent.store.state["perception_results"] for v in row.get("views",[]) if v["status"]=="admitted"}
                if admitted-committed:raise ValueError("online evidence exceeds durable capture checkpoint; use a new run or restore the complete checkpoint")
                perception.restore()
                agent.drain_perception(committed_refs=committed)
                rec.original_photos.restore(rec.frames)
                rec.photo_sampler.restore(rec.frames,root,load_depth)
                coverage=read_json(root/"coverage_progress.json") if (root/"coverage_progress.json").exists() else []
                serial=max((int(p.stem.split("-")[-1]) for p in root.glob("action-*.json")),default=0)
                seen=read_json(root/"exploration_seen.json") if (root/"exploration_seen.json").exists() else []
            monitor=TaskMapMonitor(mapping,coverage,seen)
            coverage=monitor.history
            initial=rec.traces[0]["steps"][0]["position"] if rec.traces else split["mapping"][0]["start"]
            selection=read_json(root/"mapping_task_selection.json") if args.resume and (root/"mapping_task_selection.json").exists() else []
            interrupted=None
            if args.resume:
                validate_task_traces(rec.traces,cfg["mapping_tasks"])
                next_random_task(split["mapping"],rec.traces)
                if rec.traces:
                    interrupted=interrupted_phase(rec.traces[-1])
                if tasks_only and interrupted=="POST_TASK":
                    raise ValueError("global exploration has already started")
                if continuing and (len(rec.traces)!=cfg["mapping_tasks"] or not rec.traces):
                    raise ValueError("global continuation requires all originally sampled mapping tasks")
                if not continuing and not interrupted and len(rec.traces)>=cfg["mapping_tasks"]:
                    raise ValueError("random mapping task budget exhausted; report unresolved map")

            previous=rec.traces.pop() if continuing or interrupted else None
            if continuing and (interrupted=="TASK" or previous["post_task"]["termination"] not in {
                    "global_blocked","global_partial","action_budget","decision_budget","teacher_error","skipped_by_request"}):
                raise ValueError("global continuation requires a previously incomplete global pass")

            def checkpoint(finalize=False):
                if finalize:agent.drain_perception(wait=True)
                else:agent.drain_perception()
                rec.flush_semantic_photos()
                # Invalidate a previous final semantic plan on continuation;
                # never change the underlying online acquisition ledger.
                for frame in rec.frames:
                    frame.pop("semantic_global_selection",None)
                write_jsonl(root/"teacher_trajectories.jsonl",rec.traces)
                write_json(root/"frames.json",rec.frames)
                write_json(root/"coverage_progress.json",coverage)
                write_json(root/"exploration_seen.json",sorted(monitor.seen))
                write_json(root/"frontier_history.json",rec.frontier_history.state())
                write_json(root/"hazard_observations.json",rec.fusion.hazards.report())
                write_json(root/"geometry_repair_audit.json",rec.fusion.repair_history)
                with rec.timed("fusion_checkpoint"):
                    try:
                        save_checkpoint(root,cfg,asset_identity,rec.frames,rec.fusion,rec._checkpoint_hashes)
                    except (OSError,ValueError,TypeError) as error:
                        print(f"Fusion checkpoint unavailable; export will replay evidence: {error}",flush=True)
                write_json(root/"mapping_timings.json",rec.timing_report())
                write_json(root/"original_photo_audit.json",rec.original_photos.report())
                write_json(root/"semantic_acquisition.json",{**rec.photo_sampler.report(),"rgb_archive":rec.capture_rgb_report()})
                write_json(root/"mapping_task_selection.json",selection)
                if agent is not None:
                    agent.sync_capture(rec.frames,coverage[-1] if coverage else {},
                                       [t["id"] for t in split["mapping"]],root=root)
                    if finalize:agent.transition(MapAgentPhase.SPATIAL_UNDERSTANDING)
                    agent.store.checkpoint()
                write_json(root/"capture.json",{"scene":cfg["scene"],"scene_identity":asset_identity,
                    "code_revision":revision,"code_revisions":revisions,"acquisition_options":acquisition_options,
                    "teacher":("Qoder " + teacher_cfg["model"] if teacher_cfg.get("interactive_provider")=="qoder"
                               else "GPT mapping Teacher"),"capture_sensors":sensors,
                    "original_photos":rec.original_photos.report(),
                    "semantic_acquisition":rec.photo_sampler.report(),
                    "rgb_acquisition":rec.capture_rgb_report(),
                    "tasks":len(rec.traces),"frames":len(rec.frames),"views":sum(len(f["views"]) for f in rec.frames),
                    "mapping_geometry_validation":"sensor_connected",
                    "fusion_checkpoint_version":FUSION_VERSION,
                    "teacher_call_budget":teacher_cfg["max_calls_total"],
                    "interrupted_phase":interrupted_phase(rec.traces[-1]) if rec.traces else None,
                    "mapping_coverage_ready":coverage[-1]["ready"] if coverage else None,
                    "mapping_coverage_status":coverage[-1].get("coverage_status") if coverage else None,
                    "multilevel":coverage[-1].get("multilevel") if coverage else None,
                    "multilevel_exploration_complete":coverage[-1].get("multilevel_exploration_complete") if coverage else None,
                    "uses_reference_geometry":False,"true_coverage":None,
                    "task_mapping_protocol":"task_integrated_semantic_then_global_v3",
                    "mapping_evidence_protocol":EVIDENCE_PROTOCOL,"exploration_policy_version":POLICY_VERSION,
                    "pose_source":"habitat_exact_pose_not_slam",
                    "range_source":"simulated_metric_depth_sectors" if sensors.get("mapping_range",{}).get("enabled") else "rgbd_only",
                    "mapping_task_budget":cfg["mapping_tasks"]})
                # V6: H3 owns regular semantic frame selection. Do not apply a second global filter.
                if finalize:
                    write_json(root/"global-photo-audit.json",{"status":"disabled","reason":"v6_h3_is_only_regular_selector"})

            while len(rec.traces)<cfg["mapping_tasks"]:
                task=next_random_task(split["mapping"],rec.traces)
                if task is None: break
                ident=task["id"]
                rec.begin_task()
                event_detector=EventDetector(cfg.get("event_triggers",{}))
                rec.event_detector=event_detector
                final_task=len(rec.traces)+1==cfg["mapping_tasks"]
                rec.post_scope="global_completion" if final_task else "task_integrated"
                deferred=[row for t in rec.traces for row in t.get("deferred_frontiers",[])]
                task_deferred=[]
                decisions=[];terminal="decision_budget"
                task_budget=args.max_decisions if args.max_decisions is not None else cfg["execution"]["max_actions"]
                error=None; pending_survey=None; global_gpt_requests=0; loop_events=[]
                task_end=None; post_requested=False; post_terminal=None; local_review_required=False
                if previous:
                    if ident!=previous["episode_id"]:
                        raise ValueError("resume must restore the same originally sampled task")
                    task_end=previous["task_end_step"] if interrupted!="TASK" else None
                    rec.task_boundary=task_end
                    steps=previous["steps"]
                    if continuing and not interrupted and len(steps)-1>=rec.action_limit("POST_TASK"):
                        raise ValueError("original global action budget exhausted; start a new run")
                    endpoint=steps[-1]
                    obs=sim.reset(endpoint["position"],endpoint["rotation_xyzw"])
                    pose=sim.pose()
                    rotation=endpoint["rotation_xyzw"]
                    if (dist(pose["position"],endpoint["position"])>1e-5 or
                            min(dist(pose["rotation_xyzw"],rotation),
                                dist(pose["rotation_xyzw"],[-q for q in rotation]))>1e-5):
                        raise ValueError("could not restore the exact global exploration endpoint")
                    sim.steps=steps
                    decisions=previous["decisions"]
                    if decisions and decisions[-1]["phase"]=="POST_TASK" and decisions[-1]["choice"].get("end"):
                        decisions[-1]["continued_global_pass"]=True
                    terminal=previous["terminal"]
                    post_requested=interrupted!="TASK"
                    local_review_required=previous["post_task"].get("local_review_required",False)
                    task_deferred=previous.get("deferred_frontiers",[])
                    loop_events=previous.get("mapping_loop_events",[])
                    rec.survey_history=previous.get("route_surveys",[])
                    rec.route_station_checks=previous.get("route_station_checks",[])
                    rec.survey_distance=previous.get("distance_since_last_survey_check_m",0.)
                    rec.survey_turns=previous.get("survey_turn_actions",0)
                    stage=interrupted or "POST_TASK"
                    print(f"Resuming {stage} for {ident} from step {len(steps)-1}.",flush=True)
                else:
                    selection.append({"selected_task":ident,"random_order_index":len(rec.traces),"reason":"fixed random manifest order"})
                    obs=sim.reset(task["start"],task["rotation"])
                    pose=sim.pose()["position"]
                    if not rec.traces: initial=pose
                    rec.grid.traverse(pose,pose)
                    rec.integrate(obs)
                for phase in (("POST_TASK",) if previous and interrupted!="TASK" else (("TASK","POST_TASK") if final_task else ("TASK",))):
                    if phase=="POST_TASK" and not final_task:raise ValueError("only the final task may enter global coverage")
                    if phase=="POST_TASK" and not post_requested: break
                    agent.transition(MapAgentPhase.EXPLORE_TASK if phase=="TASK" else
                        MapAgentPhase.GLOBAL_COVERAGE)
                    rec.phase=phase
                    phase_budget=task_budget if phase=="TASK" else (
                        mapping["post_task_exploration"]["final_global_max_actions"]+1 if final_task else cfg["execution"]["max_actions"])
                    if interrupted==phase:
                        phase_budget=max(1,phase_budget-sum(d["phase"]==phase for d in decisions))
                    phase_terminal="decision_budget"
                    loop_guard=MappingLoopGuard(mapping.get("loop_guard",{}))
                    for index in range(phase_budget):
                        exhausted=len(sim.steps)-1>=rec.action_limit()
                        if exhausted and not (phase=="POST_TASK" and final_task):
                            phase_terminal="action_budget"
                            break
                        agent.drain_perception()
                        current_survey=pending_survey;pending_survey=None
                        serial+=1
                        frame=rec.save(obs,ident,"decision")
                        # Full current-pose evidence BEFORE the task decision;
                        # residual in-place inspections require no teacher call.
                        if phase=="TASK":
                            obs,station_survey=rec.check_route_station(obs,ident,"before_decision")
                            if station_survey:
                                current_survey=station_survey
                                frame=rec.save(obs,ident,"decision_after_survey")
                        exhausted=len(sim.steps)-1>=rec.action_limit()
                        options=rec.options()
                        if exhausted: options={}
                        live_audit=None; local_frontiers=[]
                        stair_marks=entrances(agent.store.state)
                        floors=rec.fused_layers
                        with rec.timed("global_coverage_audit"):
                            connected,live_audit,live_evidence=assess(floors,initial,mapping,fusion=rec.fusion,
                                previous_passages=rec.frontier_history.records.values(),timed=rec.timed,stair_marks=stair_marks)
                        if live_audit.get("exploration_policy_version"):
                            receipts=rec.frontier_history.record_fused_changes(floors,frame,phase)
                            for receipt in receipts:
                                append_jsonl(root/"exploration_goals.jsonl",{"event":"fused_cell_change",**receipt})
                            # Keep the complete registry locally; the model sees only selected semantic candidates.
                            registry={k:live_audit[k] for k in
                                ("exploration_policy_version","exploration_registry_revision","raw_frontier_candidates",
                                 "observation_goals","alternate_viewpoints","suppression_audit","dispatch_frontiers")}
                            registry_path=root/"goal_registry_revisions"/(registry["exploration_registry_revision"]+".json")
                            if not registry_path.exists():write_json(registry_path,registry)
                            write_json(root/"observation_goal_registry.json",registry)
                            append_jsonl(root/"exploration_goals.jsonl",{"event":"registry_assessed","task":ident,"phase":phase,
                                "frame":frame,"policy_version":live_audit["exploration_policy_version"],
                                "registry_revision":live_audit["exploration_registry_revision"],
                                "raw_frontier_count":live_audit["raw_frontier_count"],"primary_goal_count":live_audit["primary_goal_count"],
                                "alternate_count":live_audit["alternate_viewpoint_count"],"diagnostic_count":live_audit["diagnostic_goal_count"],
                                "goals":[{"goal_id":g["goal_id"],"source_candidate_ids":g["source_candidate_ids"],
                                    "scheduling_role":g["scheduling_role"],"admission_reason":g["admission_reason"],"status":g["status"]} for g in
                                    live_audit["observation_goals"]+live_audit["alternate_viewpoints"]+live_audit["suppression_audit"]]})
                        current=sim.pose()["position"]
                        loop_event=loop_guard.observe(current,yaw_from_forward(sim.forward()),live_evidence)
                        if loop_event is not None:
                            loop_events.append({"phase":phase,"decision":serial,**loop_event})
                            print(f"Mapping loop {loop_event['kind']}: {loop_event['stage']}",flush=True)
                        local_frontiers=dispatch_rows(live_audit)
                        at=pose_floor(connected,current)
                        current_attached=at is not None and abs(at.xyz(at.index(current))[1]-current[1])<=.24
                        current_layers=connected
                        if not current_attached:
                            with rec.timed("global_coverage_audit"):
                                current_layers,local_audit,_=assess(floors,current,mapping,fusion=rec.fusion,timed=rec.timed,stair_marks=stair_marks)
                            # Retain the original connected area's unresolved targets
                            # as well as those available from this disconnected reset.
                            local_frontiers=local_frontiers+[r for r in dispatch_rows(local_audit)
                                if r.get("classification")!=PASSAGE or not any(
                                    old.get("classification")==PASSAGE and same_passage(r,old)
                                    for old in local_frontiers)]
                        tracked=rec.frontier_catalog(local_frontiers)
                        audit_history(live_audit,rec.frontier_history,tracked=tracked)
                        suspended=[f for f in tracked if f.get("exploration_suspended")]
                        catalog=[f for f in tracked if not f.get("exploration_suspended")]
                        with rec.timed("route_catalog"):
                            graph=known_routes(current_layers,current) if not exhausted else ({},{})
                        # A previously unwalked spot on already connected
                        # ground is not a new stair/frontier.
                        for row in rec.elevation_options.values():
                            endpoint=row["position"]
                            dest=pose_floor(current_layers,endpoint)
                            key=(dest.id,dest.index(endpoint)) if dest is not None else None
                            origin=[current[0],row["support_origin_y_m"],current[2]]
                            row["exploration_candidate"]=bool(row["unvisited"] and
                                near_entrance(stair_marks,origin,"up" if row["rise_m"]>0 else "down") and not
                                connected_local_step(current_layers,[origin,endpoint]) and (
                                key not in graph[0] or abs(dest.xyz(key[1])[1]-endpoint[1])>.12))
                            # During global completion, a native local step is
                            # motion evidence, not an independent exploration goal.
                            # Only the admitted remote passage may trigger it.
                            if phase=="POST_TASK":
                                row["exploration_candidate"] &= any(
                                    f.get("classification")==PASSAGE and
                                    dist(f["frontier_position"],endpoint)<=.35 and
                                    ((f.get("elevation_direction")=="up")==(row["rise_m"]>0))
                                    for f in catalog)
                        plan=rec.survey_plan()
                        routes=frontier_routes(current_layers,current,sim.forward(),options,catalog,graph,
                                               survey_yaws=plan if phase=="POST_TASK" and final_task else None,
                                               scan_yaws=rec.scan_options())
                        waypoints=navigation_targets(current_layers,current,sim.forward(),catalog,routes,graph,
                            mapping.get("waypoint_navigation",{}).get("max_waypoints",18),
                            permitted=lambda a,b: rec.forward_guard(a,b) is None)
                        if phase=="POST_TASK":
                            waypoints=[w for w in waypoints if w.get("frontier_id")]
                        route_map={r["id"]:r for r in routes}
                        # Boundary coordinates are for matching and planning, not GPT
                        # tokens; the labelled raster and compact history are sufficient.
                        catalog=[{**{k:v for k,v in f.items() if k not in {"boundary_xz_cells","local_evidence_signature","unknown_interface_cells","conflict_interface_cells","unknown_target_cells"}},
                                  "known_route_from_current":route_map.get(f["id"])} for f in catalog]
                        deferred_ids=set()
                        if phase=="TASK":
                            detour=cfg.get("mapping_agent",{}).get("max_observation_detour_m",4)
                            for f in catalog:
                                route=route_map.get(f["id"])
                                if route is None or route["known_path_distance_m"]>detour:
                                    deferred_ids.add(f["id"])
                            live_audit["scope_deferred_goal_ids"]=[f["goal_id"] for f in catalog if f["id"] in deferred_ids]
                            waypoints=[w for w in waypoints if w.get("frontier_id") not in deferred_ids]
                        local_catalog=[f for f in catalog if f["id"] not in deferred_ids]
                        targets=local_catalog if phase=="TASK" else catalog
                        context=rec.exploration_context(options,targets)
                        remaining=rec.action_limit()-(len(sim.steps)-1)
                        post_plan=[]
                        force_local_review=False
                        can_continue=False  # Task STOP never schedules a local mapping pass.
                        global_geometry_ready=bool(live_audit is not None and not geometry_completion_reasons(live_audit)
                            and not any(elevation_frontier(r) for r in rec.elevation_options.values()))
                        no_navigation_exploration_goals=bool(phase=="POST_TASK" and not catalog and
                            not any(elevation_frontier(r) for r in rec.elevation_options.values()))
                        image=root/f"view-{serial:03}.jpg"; grid_image=root/f"grid-{serial:03}.jpg"
                        instruction=task["instruction"] if phase=="TASK" else (
                            "FINAL GLOBAL MAPPING: resolve remaining reachable gaps.")
                        preview(image,obs,options,sim.pose()["position"],instruction)
                        indexed_frames={f["id"]:f for f in rec.frames}
                        with rec.timed("geometry_repair_catalog"):
                            repairs=geometry_repair.catalog(rec.fusion,rec.fused_layers,indexed_frames,
                                frame,current_survey,current,root,load_depth)
                        room_labels={};projection={}
                        boundary_map=observed_map_preview(rec,grid_image,catalog,current_layers,waypoints,repairs,
                            agent.store.state.get("semantic_cuts") if agent else None,
                            state=agent.store.state if agent else None,room_labels=room_labels,projection=projection)
                        # Share a single physical binding across reply validation,
                        # journaling and dispatch. A new decision rebuilds the map.
                        point_bindings={}
                        def resolve_point(uv):
                            key=tuple(uv)
                            if key not in point_bindings:
                                point_bindings[key]=point_target(projection,uv,current_layers,graph,current,sim.forward(),
                                                                lambda a,b:rec.forward_guard(a,b) is None)
                            return point_bindings[key]
                        request={"seq":serial,"task":ident,"instruction":instruction,"phase":phase,
                                 "perception_available":agent.perception_available,
                                 "map_selection":projection if graph[0] else {},
                                 "boundary_projection":projection if not graph[0] else {},
                                 "memory_views":memory_views(agent.store.state,frame),
                                 "task_completed":phase=="POST_TASK" and terminal=="teacher_stop","task_end_step":task_end,
                                 "mapping_task_index":len(rec.traces)+1,"mapping_task_count":cfg["mapping_tasks"],
                                 "is_final_mapping_task":final_task,"exploration_scope":rec.post_scope,
                                 "global_geometry_ready":global_geometry_ready,
                                 "no_navigation_exploration_goals":no_navigation_exploration_goals,
                                 "global_geometry_blockers":(geometry_completion_reasons(live_audit) if live_audit else [])+
                                     (["unvisited supported elevation transitions"] if any(elevation_frontier(r) for r in rec.elevation_options.values()) else []),
                                 "frontier_catalog":catalog,"local_frontier_candidates":local_catalog,
                                 "exploration_registry_revision":live_audit.get("exploration_registry_revision"),
                                 "suspended_frontier_groups":len(suspended),
                                 "suspended_frontier_ids":[f["id"] for f in suspended],
                                 "known_frontier_routes":routes,"navigation_targets":waypoints,"current_attached_to_start":current_attached,
                                 "current_height_layer":int(rec.grid.key(current)[1]),
                                 "reported_stairs":stair_marks,
                                 "observed_elevation_steps":{k:v for k,v in rec.elevation_options.items() if v["exploration_candidate"]},
                                 "observed_height_layers":[{"id":f.id,"y_m":f.y,"active_cells":int(f.nav.sum())} for f in connected],
                                 "blocked_cell_count":sum(int(f.blocked.sum()) for f in current_layers),
                                 "local_frontier_candidates_note":"Measured goals available for inspection.",
                                 "previous_deferred_frontiers":deferred+task_deferred,
                                 "local_scope_policy":"Connected routes within the detour budget.",
                                 "task_region_observations":[{"frame":d["frame"],"position":rec.frames[int(d["frame"][1:])]["pose"]["position"],
                                     "room":d["choice"].get("room"),"room_features":d["choice"].get("room_features",[]),"cues":d["choice"].get("cues",{}),
                                     "survey_cues":d["choice"].get("survey_cues",{}),"phase":d["phase"]}
                                     for d in decisions if d["choice"].get("room") or d["choice"].get("cues") or d["choice"].get("survey_cues")],
                                 "frame":frame,"boundary_map":boundary_map,"room_labels":room_labels,"mosaic":image.name,"observed_map":grid_image.name,"pose":sim.pose(),
                                 "views":list(panorama(obs)),"max_forward_steps_by_yaw":options,
                                 "scan_yaws":rec.scan_options(),"prior":[d["choice"] for d in decisions[-6:]],
                                 "exploration_strategy":"native_goal_registry",
                                 "local_review_required":force_local_review,
                                 "last_action_feedback":({"choice":decisions[-1]["choice"],
                                     **next((d["gpt_intent"] for d in reversed(decisions) if d.get("gpt_intent") and d["phase"]==phase),{}),
                                     "motion":{k:v for k,v in decisions[-1].get("motion",{}).items()
                                         if k in {"moves","failure","arrived","target_id","target_position",
                                                  "start","end","actions","observation_pause","travelled_m","known_path_distance_m","perception_status"}}} if decisions else None),
                                 "last_action_new_evidence_cells":(loop_guard.history[-1]["new_evidence_cells"]
                                     if loop_guard.history else None),
                                 "mapping_context":context,"revisit_requests":revisit,
                                 "survey_available":bool(plan),"survey_yaws":plan,"route_survey":current_survey,
                                 "post_task_available":can_continue,"post_task_possible_survey_yaws":post_plan,
                                 "current_connected_actionable_frontiers":targets,"survey_turn_actions":rec.survey_turns,
                                 "remaining_action_budget":remaining,"action_budget_exhausted":exhausted,
                                 "distance_since_last_survey_check_m":rec.survey_distance,
                                 "route_station_check":rec.route_station_checks[-1] if phase=="TASK" and rec.route_station_checks else None,
                                 "sensor_frontier_audit":({k:v for k,v in live_audit.items() if k not in {"observed_evidence_digest","actionable_frontiers","raw_frontier_candidates","observation_goals","alternate_viewpoints","suppression_audit","dispatch_frontiers"}} if live_audit else None)}
                        loop_context=loop_guard.context(loop_event)
                        if loop_context is not None:
                            request["mapping_loop_recovery"]=loop_context
                        images=[image,grid_image]
                        # V6: approved Matterport RGB-D stays in offline perception.
                        # No historical original photo is supplied as online observation.
                        final_repair_review=bool(loop_event and loop_event["stage"]=="stop" and
                            loop_guard.reserve_final_repair_review(bool(repairs)))
                        if final_repair_review:
                            request["geometry_repair_only_on_final_recovery"]=True
                            loop_events.append({"phase":phase,"decision":serial,
                                "kind":"last_geometry_repair_opportunity","stage":"gpt_review"})
                        if repairs:
                            repair_image=geometry_repair.review_image(repairs,indexed_frames,root,
                                root/f"geometry-repair-evidence-{serial:03}.jpg",tile=image_tile(cfg))
                            images.append(repair_image)
                            request["geometry_repair_candidates"]=geometry_repair.public(repairs)
                            request["geometry_repair_image"]=repair_image.name
                        if decisions and "geometry_repair_audit" in decisions[-1]:
                            previous_edit=decisions[-1]["geometry_repair_audit"]
                            request["last_geometry_repair"]={k:v for k,v in previous_edit.items()
                                if k not in {"target_cells","applied_cells","new_nav_cells"}}
                        if current_survey:
                            survey_image=root/f"survey-{serial:03}.jpg"
                            rec.survey_image(current_survey,survey_image);images.append(survey_image)
                            request["survey_image"]=survey_image.name
                        # Deferred frontier summaries remain in the structured context.
                        # Do not resend the whole historical photo pool.
                        signals=[("MAP_OBSERVATION_CONFLICT",str(r["id"])) for r in repairs]
                        # Signals describe changes observed since the last decision.
                        if phase=="POST_TASK":
                            for eid,obj in agent.store.state["online_instances"].items():
                                if obj.get("position") is not None and dist(current,obj["position"])<=cfg.get("event_triggers",{}).get("portal_proximity_m",1.5):
                                    signals.append(("APPROACH_PORTAL" if obj.get("category") in {"door","doorway"} else "NEW_LANDMARK_CANDIDATE",eid))
                        previous_motion=decisions[-1].get("motion",{}) if decisions else {}
                        if previous_motion.get("observation_pause"):
                            signals.append(("AGENT_OBSERVATION_PAUSE",str(serial-1)))
                        active_target=next((t for t in waypoints if
                            previous_motion.get("target_position") is not None and
                            t.get("floor_id")==previous_motion.get("target_floor_id") and
                            dist(t["position"],previous_motion["target_position"])<=.05),None)
                        active_target=active_target if previous_motion.get("failure")=="cognition_due" else None
                        active_room=agent.store.state.get("active_room")
                        room=agent.store.state.get("room_knowledge",{}).get(active_room,{})
                        acquisition=indexed_frames[frame].get("semantic_acquisition",{})
                        if room.get("status") in {"observing","needs_more_evidence"} and any(v.get("selected") for v in acquisition.values()):
                            signals.append(("ROOM_SELECTED_VIEW",str(indexed_frames[frame].get("geometry_reused_from") or frame)))
                        last_observation=room.get("last_observation",{})
                        if last_observation.get("revision",0)>room.get("last_assessed_revision",0):
                            signals.append(("ROOM_GAP_REASSESSMENT",str(last_observation["revision"])))
                        last_joint=agent.store.state["joint_decisions"].get(f"{ident}:{serial-1}",{})
                        pending_stairs=[m for m in last_joint.get("stair_measurements",[]) if m.get("pending")]
                        if pending_stairs:
                            request["unlocated_stairs_last_turn"]=pending_stairs
                        if phase=="POST_TASK" and last_joint.get("perception_status") in {"completed","partial_or_unresolved"}:
                            signals.append(("PERCEPTION_RESULT",str(serial-1)))
                        if active_target is not None:
                            signals.extend(rec.route_cognition_signals(active_target))
                        if previous_motion.get("exploration_locked") and previous_motion.get("arrived"):
                            signals.append(("EXPLORATION_ARRIVAL",str(serial-1)))
                        if previous_motion.get("failure") not in {None,"cognition_due"}:
                            signals.append(("NATIVE_ROUTE_FAILURE",str(serial-1)))
                        event=event_detector.detect(task=(ident,phase),position=current,heading=yaw_from_forward(sim.forward()),
                            now=perf_counter(),needs_navigation=active_target is None or bool(loop_event),signals=signals,
                            approved_route=active_target is not None)
                        if active_target is not None:
                            request["approved_navigation_target_id"]=active_target["id"]
                        request["cognition_event"]={"type":event.event_type,"reasons":list(event.reasons),
                            "requires_joint_cognition":event.requires_joint_cognition,
                            "spatial_cognition_required":event.spatial_cognition_required,
                            "navigation_replan_required":event.navigation_replan_required,
                            "event_fingerprint":event.event_fingerprint}
                        write_json(root/"request.json",{**request,"teacher_system":build_joint_prompt(
                            {**request,"room_exploration_policy":agent.room_policy})})
                        write_json(root/"native_requests"/f"{serial:06d}.json",request)
                        print(f"Decision {serial} {phase} {ident}: {options}",flush=True)
                        command=root/f"action-{serial:03}.json"
                        try:
                            global_phase=phase=="POST_TASK" and final_task
                            review=bool(loop_event and loop_event["stage"]=="gpt_review") or final_repair_review
                            loop_stop=False; loop_review_called=False
                            raw=None
                            if loop_event and loop_event["stage"]=="stop" and not final_repair_review:
                                raw=blocked_choice(request,"Mapping loop persisted after GPT recovery; keep unresolved geometry unknown.")
                                loop_stop=True
                            elif exhausted and not final_repair_review:
                                raw=({"end":True,"reason":"Measured coverage checks passed at the action limit."}
                                     if global_phase and global_geometry_ready else
                                     blocked_choice(request,"Action budget exhausted with unresolved evidence."))
                            elif not review:
                                raw=agent.native_continuation(request)
                            if raw is None and not agent.decision_budget_available(request):
                                raw=blocked_choice(request,"Decision budget exhausted; leave remaining gaps unresolved.")
                                loop_stop=loop_guard.recovering
                            decision_source="geometry" if raw is not None else "gpt"
                            if raw is None:
                                before=agent.model_requests
                                loop_review_called=review
                                try:
                                    with rec.timed("gpt"):
                                        agent.observe(indexed_frames[frame],root=root)
                                        for fid in set((current_survey or {}).get("frames",{}).values())-{frame}:
                                            if fid in indexed_frames:agent.observe(indexed_frames[fid],root=root)
                                        raw=agent.decide(teacher,request,images,supplement_enabled=False,resolve_point=resolve_point,
                                            map_floor=next((f for f in current_layers if f.id==projection.get("layer")),None),
                                            evidence_root=root,evidence_budgets=(cfg.get("cognition",{}).get("max_images",3),
                                            cfg.get("cognition",{}).get("complex_max_images",4)))
                                except TeacherError:
                                    if not review: raise
                                    raw=blocked_choice(request,"GPT loop recovery unavailable; stop without claiming completion.")
                                    decision_source="geometry";loop_stop=True
                                finally:
                                    if global_phase:global_gpt_requests+=agent.model_requests-before
                            if "_invalid_agent_action" in raw:
                                raw=blocked_choice(request,"Unresolved model validation error: "+raw["_validation_error"])
                                decision_source="geometry"
                                loop_stop=review
                            request=bind_point(request,raw.get("map_point"),resolve_point)
                            choice=validate_action(raw,request)
                            if final_repair_review and choice.get("end"):
                                choice=validate_action(blocked_choice(request,
                                    "Final geometry repair review found no supported correction."),request)
                                loop_stop=True
                            if loop_guard.forbids(choice,request):
                                # Even GPT cannot request the same failed action
                                # at the same pose without new evidence.
                                loop_events.append({"phase":phase,"decision":serial,"kind":"repeated_after_review",
                                                    "stage":"stop","rejected_choice":choice})
                                choice=validate_action(blocked_choice(request,
                                    "Recovery repeated a failed loop action without new evidence; stop."),request)
                                decision_source="geometry";loop_stop=True
                            write_json(command,choice)
                            if agent is not None:
                                agent.record_validated(request,choice,decision_source)
                        except (TeacherError,ValueError,OSError,KeyError,TypeError) as exc:
                            error=exc;phase_terminal="teacher_error"
                            break
                        note={"frame":frame,"choice":choice,"decision_source":decision_source,"phase":phase,"route_survey":current_survey,
                              "step_index":len(sim.steps)-1};decisions.append(note)
                        if decision_source=="gpt":
                            nav=agent.store.state["joint_decisions"].get(f"{ident}:{serial}",{}).get("navigation",{})
                            if nav:
                                note["gpt_intent"]={k:nav[k] for k in ("purpose","reason")}
                        if loop_context is not None:
                            note["mapping_loop_recovery"]=loop_context
                            note["loop_gpt_review_requested"]=loop_review_called
                        if loop_stop:
                            note["loop_blocked"]=True
                            if not any(r["decision"]==serial and r["stage"]=="stop" for r in loop_events):
                                loop_events.append({"phase":phase,"decision":serial,
                                    "kind":"recovery_terminated","stage":"stop","reason":choice["reason"]})
                        apply_marks(rec.fusion,{f["id"]:f for f in rec.frames},note,load_depth,root)
                        if choice.get("hazards"): rec.sync_grid()
                        by_id={f["id"]:f for f in catalog}
                        # No model-directed geometry deferral. Scope exclusions
                        # are recomputed by the program and retain goal identity.
                        for item in choice.get("deferred_frontiers",[]):
                            label=item.get("view","front")
                            surveyed=(current_survey or {}).get("frames",{}).get(label)
                            evidence_ref=f"{surveyed}:front" if surveyed else f"{frame}:{label}"
                            task_deferred.append({**by_id[item["id"]],"reason":item["reason"],
                                                  "frame":frame,"evidence_ref":evidence_ref,"task":ident})
                        note["deferred_frontier_evidence"]=task_deferred[-len(choice["deferred_frontiers"]):] if choice.get("deferred_frontiers") else []
                        if choice.get("stop") or choice.get("end"):
                            if phase=="POST_TASK" and final_task:
                                phase_terminal=("global_blocked" if choice.get("blocked") else
                                                "global_partial" if choice.get("partial") else "global_complete")
                            else:
                                phase_terminal="loop_blocked" if loop_stop else (
                                    "teacher_stop" if choice.get("stop") else (
                                    "teacher_end" if phase=="POST_TASK" else "teacher_unresolved"))
                            if phase=="TASK":
                                post_requested=False
                            break
                        from .room_exploration import begin_observation
                        begin_observation(agent.store,request)
                        execution_frame_start=len(rec.frames)
                        if choice.get("geometry_repair"):
                            edit=choice["geometry_repair"]
                            target=next(r for r in repairs if r["id"]==edit["target_id"])
                            with rec.timed("geometry_repair_apply"):
                                audit=geometry_repair.apply(rec.fusion,target,edit,frame=frame,decision=serial)
                                rec.sync_grid()
                                repaired_layers,repaired_audit,_=assess(rec.fused_layers,initial,mapping,
                                                                          fusion=rec.fusion,timed=rec.timed,search_elevation=False)
                            audit.update(before_connected_cells=live_audit["active_cells"],
                                after_connected_cells=repaired_audit["active_cells"],
                                connected_gain_cells=repaired_audit["active_cells"]-live_audit["active_cells"],
                                before_map=grid_image.name,evidence_image=request["geometry_repair_image"],
                                after_map=f"geometry-repair-after-{serial:03}.jpg",
                                task=ident,phase=phase,position=current)
                            observed_map_preview(rec,root/audit["after_map"],floors=repaired_layers)
                            note["geometry_repair_audit"]=audit
                            append_jsonl(root/"geometry_repairs.jsonl",audit)
                            print(f"GPT geometry repair {target['id']}: {audit['status']}, "
                                  f"{audit['connected_gain_cells']} connected cells gained",flush=True)
                            loop_guard.acknowledge_repair(current,audit["connected_gain_cells"])
                            note["motion"]={"moves":0,"geometry_repair":audit["status"]}
                            loop_guard.record(choice,request,note["motion"])
                            joint_row=agent.store.state["joint_decisions"].get(f"{ident}:{serial}",{})
                            if joint_row.get("observation_request") and (note["motion"].get("arrived") or (choice.get("survey") or choice.get("steps")==0) and not note["motion"].get("failure")):
                                rec.save(obs,ident,"decision")
                            agent.record_execution(request,note["motion"],rec.frames[execution_frame_start:],root)
                            continue
                        if choice.get("tool"):
                            result=agent.store.state["joint_decisions"][f"{ident}:{serial}"]
                            note["motion"]={"moves":0,"actions":0,"tool":choice["tool"],"perception_status":result["perception_status"]}
                        elif choice.get("survey"):
                            focused=by_id.get(choice.get("frontier_id"),{}).get("frontier_position")
                            obs,pending_survey=(rec.survey(obs,ident,"teacher_requested",frontier_position=focused)
                                                if focused is not None else rec.survey(obs,ident,"teacher_requested"))
                            note["motion"]={"moves":0,"survey":pending_survey}
                        elif choice.get("navigate_to"):
                            target=next(t for t in request["navigation_targets"] if t["id"]==choice["navigate_to"])
                            route_start=perf_counter()
                            joint_row=agent.store.state["joint_decisions"].get(f"{ident}:{serial}",{})
                            exploration_route_locked=bool(phase=="TASK" and joint_row.get("observation_request"))
                            obs,motion=rec.navigate_to(target,ident,obs,exploration_locked=exploration_route_locked,
                                observe_after_m=joint_row.get("observe_after_m"))
                            motion["seconds"]=round(perf_counter()-route_start,3)
                            print(f"Waypoint {target['id']}: {motion['moves']} moves, {motion['actions']} actions, "
                                  f"{motion['replans']} replans, {motion['seconds']:.2f}s",flush=True)
                            note["motion"]=motion
                            if motion["surveys"]: pending_survey=motion["surveys"][-1]
                        else:
                            obs,motion=rec.execute(choice["yaw"],choice["steps"],ident,obs)
                            note["motion"]=motion
                            if motion.get("surveys"): pending_survey=motion["surveys"][-1]
                        loop_guard.record(choice,request,note["motion"])
                        joint_row=agent.store.state["joint_decisions"].get(f"{ident}:{serial}",{})
                        if joint_row.get("observation_request") and (note["motion"].get("arrived") or (choice.get("survey") or choice.get("steps")==0) and not note["motion"].get("failure")):
                            rec.save(obs,ident,"decision")
                        if choice.get("goal_id"):
                            note["motion"].update({k:choice[k] for k in ("goal_id","goal_revision","viewpoint_id","observation_purpose","frontier_id") if k in choice})
                            append_jsonl(root/"exploration_goals.jsonl",{"event":"observation_execution","task":ident,"phase":phase,
                                "frame":frame,"policy_version":live_audit.get("exploration_policy_version"),
                                "registry_revision":live_audit.get("exploration_registry_revision"),
                                "goal_id":choice["goal_id"],"goal_revision":choice.get("goal_revision"),
                                "viewpoint_id":choice.get("viewpoint_id"),"failure":note["motion"].get("failure"),
                                "arrived":note["motion"].get("arrived"),"new_frame_ids":[f["id"] for f in rec.frames[execution_frame_start:]],
                                "observation_verified":False})
                        agent.record_execution(request,note["motion"],rec.frames[execution_frame_start:],root)
                        if choice.get("frontier_id"):
                            motion=note["motion"]
                            outcome=motion.get("failure") or ("arrived" if motion.get("arrived") else "advanced" if motion.get("moves") else "view_inspected")
                            attempted_pose=sim.pose()["position"]
                            rec.frontier_history.record(choice["frontier_id"],rec.frames[-1]["id"],attempted_pose,choice.get("yaw"),outcome,
                                                        heading=float(yaw_from_forward(sim.forward())),
                                                        approach_position=route_map.get(choice["frontier_id"],{}).get("approach_position"))
                    if phase=="TASK":
                        from .room_exploration import finish_room
                        if error is None:finish_room(agent.store,phase_terminal)
                        terminal=phase_terminal
                        task_end=len(sim.steps)-1
                        rec.task_boundary=task_end
                        rec.save(obs,ident,"task_end")
                        # Do not start a local mapping pass after the task endpoint.
                        local_review_required=False
                        if final_task and error is None:
                            if tasks_only:
                                post_terminal="skipped_by_request"
                            else:
                                post_requested=True
                        if error is not None: break
                    else:
                        post_terminal=phase_terminal
                        rec.save(obs,ident,"post_task_end")
                        if error is None:
                            labels, projection = {}, {}
                            final_cuts = observed_map_preview(rec,root/"final-grid.jpg",floors=rec.fused_layers,
                                cuts=agent.store.state["semantic_cuts"],state=agent.store.state,
                                room_labels=labels,projection=projection)
                            write_json(root/"final-grid.json",dict(projection=projection,room_labels=labels,
                                       boundary_map=final_cuts,termination=post_terminal))
                trace={"episode_id":ident,"instruction":task["instruction"],"terminal":terminal,
                       "task_end_step":task_end,"decisions":decisions,"steps":sim.steps,
                       "post_task":{"requested":post_requested,"scope":rec.post_scope,"termination":post_terminal,
                                    "local_review_required":local_review_required,
                                    "actions":len(sim.steps)-1-task_end},
                       "deferred_frontiers":task_deferred,
                       "route_surveys":rec.survey_history,"survey_turn_actions":rec.survey_turns,
                       "route_station_checks":rec.route_station_checks,
                       "distance_since_last_survey_check_m":rec.survey_distance}
                trace["reported_stairs"]=entrances(agent.store.state)
                trace["global_geometry_decisions"]=sum(d["phase"]=="POST_TASK" and d.get("decision_source")=="geometry" for d in decisions)
                trace["global_gpt_requests"]=(previous or {}).get("global_gpt_requests",0)+global_gpt_requests
                trace["mapping_loop_events"]=loop_events
                rec.traces.append(trace)
                audit=rec.coverage(initial,monitor,rec.traces)
                print(f"After {len(rec.traces)} tasks: {audit['actionable_frontier_groups']} actionable frontiers; "
                      f"{audit['new_observed_cells']} new evidence states; ready={audit['ready']}; "
                      f"coverage={audit['coverage_status']} (true coverage unknown)",flush=True)
                checkpoint(finalize=(error is None and audit["ready"] and
                                     len(rec.traces)==cfg["mapping_tasks"]))
                if error is not None: raise error
                previous=None
                interrupted=None
                print(f"Completed {ident}: {terminal} ({task_end} task actions; {len(sim.steps)-1-task_end} {rec.post_scope} mapping actions)",flush=True)
            agent.drain_perception(wait=True)
            if tasks_only:
                print("Task capture saved. Global exploration and map freeze skipped.",flush=True)
            elif not coverage[-1]["ready"]:
                print("Map is not exportable; inspect coverage_progress.json for safety/protocol blockers.",flush=True)
            elif coverage[-1]["coverage_status"]=="partial":
                print("Exportable sensor-connected map with unresolved coverage; unknown cells remain non-navigable.",flush=True)


from ..performance import timed, record_details

@timed("capture")
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-decisions", type=int, help="mapping task decision cap; official profile defaults to action budget")
    parser.add_argument("--teacher-max-calls",type=int,help="explicit total GPT-call cap, including existing ledger when resuming")
    parser.add_argument("--resume",action="store_true",help="continue the next pre-sampled random task within the existing task budget")
    scope=parser.add_mutually_exclusive_group()
    scope.add_argument("--tasks-only",action="store_true",help="stop after the last sampled task")
    scope.add_argument("--continue-global",action="store_true",
                        help="resume incomplete global exploration from its last recorded pose")
    parser.add_argument("--no-detector",action="store_true",help="disable semantic detector during diagnostic capture")
    parser.add_argument("--revisit",help="whole-map review_status.json with known node revisits")
    args = parser.parse_args(argv)
    if args.max_decisions is not None and args.max_decisions<=0:
        parser.error("--max-decisions must be positive")
    try:
        collect(args, read_json(args.config))
    finally:
        timing_path=Path(args.output)/"mapping_timings.json"
        if timing_path.is_file():
            record_details("capture_internal",read_json(timing_path))
