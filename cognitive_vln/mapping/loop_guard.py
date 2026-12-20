"""Bounded, evidence-aware mapping loop detection and recovery.

Decisions are compared in actual XYZ, not transient waypoint/frontier labels.
Known-space transit and ordinary forward steps are not loops. A repeated
inspection or path is interrupted only when it fails to add meaningful geometry.
"""
from collections import deque
from math import hypot


def nearby(a,b,position_m=.20,height_m=.12):
    return hypot(a[0]-b[0],a[2]-b[2])<=position_m and abs(a[1]-b[1])<=height_m


def return_indices(positions,position_m=.20,height_m=.12):
    """Distinct visits to the last position, separated by a real excursion."""
    if not positions:
        return []
    goal=positions[-1]
    visits=[]
    in_visit=False
    for i,p in enumerate(positions):
        near=nearby(p,goal,position_m,height_m)
        if near and not in_visit:
            visits.append(i)
        in_visit=near
    return visits


def _heading(yaw):
    return int(round(float(yaw)/15))*15%360


def _action(choice,request,heading):
    if choice.get("stop") or choice.get("end"):
        return None
    if choice.get("tool"):return {"kind":"tool","tool":choice["tool"],"ref":choice.get("ref")}
    if choice.get("geometry_repair"):
        return {"kind":"geometry_repair","target_id":choice["geometry_repair"]["target_id"]}
    if choice.get("navigate_to"):
        target=next((t for t in request.get("navigation_targets",[])
                     if t["id"]==choice["navigate_to"]),None)
        return {"kind":"navigate_to","xyz":list(target["position"]),
                "floor_id":target["floor_id"]} if target else None
    if choice.get("survey"):
        row=next((f for f in request.get("frontier_catalog",[])
                  if f["id"]==choice.get("frontier_id")),None)
        return {"kind":"survey","xyz":list(row["frontier_position"]) if row else None}
    if "yaw" in choice and "steps" in choice:
        return {"kind":"move" if choice["steps"] else "scan",
                "heading":_heading(heading+choice["yaw"]),"steps":choice["steps"]}
    return None


def same_action(a,b,position_m=.20,height_m=.12):
    if a is None or b is None or a["kind"]!=b["kind"]:
        return False
    if a["kind"]=="tool":return a==b
    if a["kind"]=="geometry_repair":
        return a["target_id"]==b["target_id"]
    if a["kind"]=="navigate_to" and a["floor_id"]!=b["floor_id"]:
        return False
    if a["kind"] in {"navigate_to","survey"}:
        x,y=a["xyz"],b["xyz"]
        return (x is None and y is None) or (x is not None and y is not None and
                nearby(x,y,position_m,height_m))
    return a["heading"]==b["heading"] and a["steps"]==b["steps"]


class MappingLoopGuard:
    def __init__(self,settings=None):
        settings=settings or {}
        self.window=max(6,int(settings.get("window_decisions",12)))
        self.repeats=max(2,int(settings.get("repeat_count",3)))
        self.stationary=max(self.repeats,int(settings.get("stationary_decisions",5)))
        self.min_gain=max(1,int(settings.get("min_new_evidence_cells",6)))
        self.radius=float(settings.get("position_tolerance_m",.20))
        self.height=float(settings.get("height_tolerance_m",.12))
        self.history=deque(maxlen=max(self.window,self.stationary,self.repeats*2+1))
        self.seen=set()
        self.stationary_limit=max(self.stationary,int(settings.get("stationary_inspection_limit",12)))
        self.stationary_recovery_limit=max(1,int(settings.get("stationary_recovery_limit",2)))
        self.stationary_radius=max(self.radius,.35)
        self.stationary_anchor=None
        self.inspections=0
        self.stationary_review_at=None
        self.final_repair_review_used=False
        self.current=None
        self.heading=0
        self.pending=None
        self.recovering=False
        self.recovery_gain=0
        self.escaped=0
        self.avoid=[]
        self.loop_poses=[]
        self.events=[]

    def near(self,a,b):
        return nearby(a,b,self.radius,self.height)

    def same(self,a,b):
        return same_action(a,b,self.radius,self.height)

    def record(self,choice,request,motion):
        action=_action(choice,request,self.heading)
        if action is not None:
            self.pending={"start":list(self.current),"start_heading":_heading(self.heading),
                          "action":action,"outcome":(None if motion.get("failure")=="cognition_due" else motion.get("failure")) or
                          ("arrived" if motion.get("arrived") else
                           "advanced" if motion.get("moves") else "inspected")}

    def _reset_recovery(self):
        self.recovering=False
        self.final_repair_review_used=False
        self.recovery_gain=0
        self.escaped=0
        self.avoid=[]
        self.loop_poses=[]
        self.history.clear()

    def reserve_final_repair_review(self,has_candidates):
        """One last non-motion correction opportunity, never another scan loop."""
        if not has_candidates or self.final_repair_review_used:
            return False
        self.final_repair_review_used=True
        return True

    def acknowledge_repair(self,position,connected_gain):
        """A real reopened connected route is progress, not another scan."""
        if connected_gain<=0: return
        self._reset_recovery()
        self.stationary_anchor=list(position)
        self.stationary_review_at=None
        self.inspections=0

    def observe(self,position,heading,evidence):
        """Finish the previous decision against the latest independently fused map."""
        self.current=list(map(float,position));self.heading=float(heading)
        # Semantic relabeling (especially glass candidates) and derived
        # connectivity/frontier state changes are not new measured geometry.
        measured={(x,z,floor) for x,z,kind,floor in evidence
                  if kind in {"free","occupied","support_boundary"}}
        new=measured-self.seen
        self.seen.update(measured)
        if self.stationary_anchor is None or not nearby(
                self.current,self.stationary_anchor,self.stationary_radius,self.height):
            self.stationary_anchor=list(self.current)
            self.inspections=0
            self.stationary_review_at=None
        if self.pending is None:
            return None
        if nearby(self.pending["start"],self.stationary_anchor,self.stationary_radius,self.height):
            self.inspections+=1
        row={**self.pending,"end":self.current,"end_heading":_heading(heading),
             "new_evidence_cells":len(new)}
        self.pending=None
        self.history.append(row)
        # Even genuinely new pixels cannot justify endless inspections from
        # one station. Once reviewed, only a bounded number of extra actions
        # are allowed before reporting unresolved blockage.
        if self.stationary_review_at is not None and (
                self.inspections-self.stationary_review_at>=self.stationary_recovery_limit):
            return self._trigger("stationary_inspection_budget_exhausted",[row],force_stop=True)
        if self.inspections>=self.stationary_limit and self.stationary_review_at is None:
            return self._trigger("stationary_inspection_budget",list(self.history))
        if self.recovering:
            self.recovery_gain+=len(new)
            outside=not any(self.near(self.current,p) for p in self.loop_poses)
            moved=not self.near(row["start"],row["end"])
            self.escaped=self.escaped+1 if outside and moved else 0
            # Real new map evidence or sustained motion out of the loop makes
            # a later independent recovery legitimate.
            if ((self.recovery_gain>=self.min_gain and
                 self.stationary_review_at is None) or self.escaped>=2):
                self._reset_recovery()
                return None
        rows=list(self.history)
        # A single macro can itself have contained a verified native loop.
        if row["outcome"]=="route_stalled":
            return self._trigger("native_route_stalled",[row])
        # Same action from the same vicinity, even if target labels changed.
        matched=[i for i,r in enumerate(rows) if self.near(r["start"],row["start"]) and
                 self.same(r["action"],row["action"])]
        if len(matched)>=self.repeats:
            tail=rows[matched[-self.repeats]:]
            # Similar starts alone are insufficient if the robot is actually
            # progressing slowly along a corridor.
            if self._no_gain(tail) and self.near(tail[0]["start"],row["end"]):
                return self._trigger("repeated_action",tail)
        # Detect A-B-A-B-A and larger spatial cycles independently of heading.
        visits=return_indices([rows[0]["start"]]+[r["end"] for r in rows],self.radius,self.height)
        if len(visits)>=self.repeats:
            tail=rows[visits[-self.repeats]:]
            # A short A-B shuttle can keep adding derived raster cells as
            # fusion settles. Three returns over the same two measured poses
            # are a hard loop even if the evidence counter is still increasing.
            endpoints=[tail[0]["start"]]+[r["end"] for r in tail] if tail else []
            clusters=[]
            for position in endpoints:
                if not any(self.near(position,p) for p in clusters):clusters.append(position)
            shuttle=len(clusters)==2 and len(tail)>=2*(self.repeats-1) and all(
                r["action"]["kind"]=="move" and not self.near(r["start"],r["end"]) for r in tail)
            if self._no_gain(tail) or shuttle:
                return self._trigger("repeated_position_cycle",tail)
        # In-place turns, failed advances and redundant surveys can also stall.
        tail=rows[-self.stationary:]
        if (len(tail)==self.stationary and
                all(self.near(r["start"],self.current) and self.near(r["end"],self.current) for r in tail)
                and self._no_gain(tail)):
            return self._trigger("no_motion_or_evidence",tail)
        return None

    def _no_gain(self,rows):
        return sum(r["new_evidence_cells"] for r in rows)<self.min_gain

    def _trigger(self,kind,rows,force_stop=False):
        stopping=force_stop or self.recovering
        event={"kind":kind,"stage":"stop" if stopping else "gpt_review",
               "position":list(self.current),"new_evidence_cells":sum(r["new_evidence_cells"] for r in rows),
               "recent_actions":rows[-self.window:]}
        self.events.append(event)
        if not stopping:
            if all(nearby(r["start"],self.current,self.stationary_radius,self.height) and
                   nearby(r["end"],self.current,self.stationary_radius,self.height) for r in rows):
                self.stationary_review_at=self.inspections
            self.recovering=True
            self.recovery_gain=0;self.escaped=0
            self.loop_poses=[p for r in rows for p in (r["start"],r["end"])]
            self.avoid=list(rows)
            self.history.clear()
        return event

    def forbids(self,choice,request):
        """Do not execute the same loop leg again after a recovery review.

        Reuse becomes legal once new evidence or a genuine escape resets it.
        """
        if not self.recovering:
            return False
        action=_action(choice,request,self.heading)
        return action is not None and any(
            self.same(r["action"],action) and (self.near(r["start"],self.current) or
                (r["outcome"]=="route_stalled" and r["action"]["kind"]=="navigate_to"))
            for r in self.avoid)

    def context(self,event=None):
        if event is None and not self.recovering:
            return None
        return {"event":event,"recovery_active":self.recovering,
                "avoid_repeating":[{"from_xyz":r["start"],"action":r["action"],
                                    "outcome":r["outcome"]} for r in self.avoid[-self.window:]],
                "instruction":"Use a genuinely different safe action or report unresolved blockage. Do not repeat the failed loop."}


def blocked_choice(request,reason):
    """A loop stop is never a successful task STOP or global completion."""
    result={"end":True,"reason":reason}
    if request["phase"]=="POST_TASK":
        if request.get("exploration_scope")!="global_completion":raise ValueError("no local post-task mapping phase")
        result["blocked"]=True
    return result
