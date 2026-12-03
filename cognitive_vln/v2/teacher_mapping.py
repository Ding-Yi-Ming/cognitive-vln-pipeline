"""Shared prompts and a budgeted JSON GPT client for mapping and final review."""
import base64
import json
from pathlib import Path
from time import perf_counter
import urllib.request

from ..io import append_jsonl, digest, file_digest, write_json, read_json
from ..pipeline.teacher import Teacher, TeacherError

MAPPING_PROMPT = """You are a navigation Teacher building a reusable indoor evidence map during
randomly assigned navigation tasks. Do not select, replace or reorder tasks. You receive the
original instruction, actual pose and history, RGB-D-derived safe options, acquired map, and
unobserved frontier hints. Never use benchmark goals, reference routes or an official map.
TASK: complete the instruction. While moving, actively observe surroundings, side passages,
doorways, intersections and rooms, not just the forward view. Prefer equally suitable routes
that reveal unobserved areas. Spend observation effort on UNKNOWN or inconsistent evidence;
do not deliberately re-scan already well-observed viewpoints or closed boundaries. Passing
known areas and acquiring live safety observations is fine. The controller proposes
evidence-driven survey_yaws; if useful, request survey:true to observe novel directions using
real official turns. Do not blindly perform 360-degree scans or repeatedly scan the same view.
Describe actual landmarks, room layout and door/room connections; survey_cues refer only to the
labelled actual survey frames and ordinary cues to the current camera views.
When the instruction is complete, output stop:true immediately; this records the task endpoint.
Optionally include explore_after_stop:true IF worthwhile reachable gaps remain and budget permits.
Use false if further exploration would repeat known information, is unsafe, or unnecessary.
No minimum extra exploration or decision count is required.
POST_TASK: the navigation task is already finished, and its result cannot change. You may
continue mapping from the actual current pose, following safe options toward reachable unknown
frontiers, inspecting a new opening or connecting separately observed regions. Use already
known space as transit when it leads toward an unexplored area. Never wander through fully
observed areas solely to collect duplicate frames. At any point output end:true if no useful safe
new observation is available or you choose to finish. Do not output stop:true again.
Unknown is neither a wall nor confirmed free; never invent geometry or connect across walls.
No teleportation or official pathfinder queries. The controller validates actual actions with
depth and collision checks. Both phases share the finite physical action budget. Prioritize
navigation progress in TASK; do not needlessly consume its action allowance.
Output one JSON object: yaw, steps, room, cues (view-name -> visible descriptions), reason,
uncertainty (list), optional survey_cues; OR survey:true (only when available); OR
stop:true, explore_after_stop:true/false (TASK complete); OR end:true (unresolved in TASK,
or finish mapping in POST_TASK). Choose only safe listed yaw/step or scan_yaws options.
Only acquired evidence establishes the map; never claim total environmental coverage."""

REVIEW_PROMPT = """You are the final indoor evidence-map reviewer. Review the COMPLETE
sensor-derived map, all indexed observation contact sheets and the supplied geometry audit.
This is a reusable scene map, not a task-answer list. Identify observed unresolved frontiers, possible unexplored openings, questionable
room/door connections, duplicated objects, ambiguous landmark names and every isolated
or unverified region. Use only supplied frame/view references. Unknown is not a wall or free:
request additional observation near a known node during a later randomly scheduled task or its optional exploration if evidence is insufficient. Do not redraw walls,
invent a route, change occupancy, or connect disconnected components. Geometry is enforced
by the controller and sensor-only graph checks. No reference map is used for building or review. Produce reusable room, portal and landmark
annotations with coordinate-localization image picks, relationships, and explicit uncertainty.
Use distinct regions supported by several observed anchors rather than painting a whole floor
with one large radius. Add seeds in connected passages and transition areas.
A revisit needed to resolve geometry is blocking: report it; do not declare the map finished.
No evaluation instructions, goals, reference paths, or official navigation nodes are available.
Return only the requested JSON schema. All image picks use normalized [0,1] coordinates within
the labelled individual view (not the entire contact sheet)."""

def validate_action(choice, request):
    if request.get("phase") not in {"TASK","POST_TASK"}:
        raise ValueError("invalid mapping phase")
    if not isinstance(choice,dict):
        raise ValueError("teacher choice must be an object")
    if any(k in choice and type(choice[k]) is not bool for k in ("stop","end","survey","explore_after_stop")):
        raise ValueError("phase/action flags must be JSON booleans")
    if sum(bool(choice.get(k)) for k in ("stop","end","survey"))>1:
        raise ValueError("choose just one of STOP, END or SURVEY")
    if "explore_after_stop" in choice and not choice.get("stop"):
        raise ValueError("post-task exploration can only be requested with task STOP")
    if choice.get("stop"):
        if request["phase"]!="TASK":
            raise ValueError("STOP is reserved for the task phase")
        if choice.get("explore_after_stop") and not request.get("post_task_available",False):
            raise ValueError("optional post-task exploration is unavailable")
    elif choice.get("survey"):
        if not request.get("survey_available"):
            raise ValueError("survey unavailable at this pose or action budget")
    elif not choice.get("end"):
        yaw,count=choice.get("yaw"),choice.get("steps")
        if type(yaw)!=int or type(count)!=int or not ((count==0 and yaw in request.get("scan_yaws",[])) or 1<=count<=request["max_forward_steps_by_yaw"].get(f"{yaw:+d}",0)):
            raise ValueError("invalid or unsafe mapping action")
    if not isinstance(choice.get("cues",{}),dict):
        raise ValueError("cues must map view names to descriptions")
    for view,values in choice.get("cues",{}).items():
        if view not in request["views"] or not isinstance(values,list) or any(not isinstance(v,str) for v in values):
            raise ValueError("unbound semantic cue")
    if not isinstance(choice.get("survey_cues",{}),dict):
        raise ValueError("survey_cues must map actual survey labels to descriptions")
    for view,values in choice.get("survey_cues",{}).items():
        if view not in (request.get("route_survey") or {}).get("frames",{}) or not isinstance(values,list) or any(not isinstance(v,str) for v in values):
            raise ValueError("unbound survey cue")
    if "room" in choice and not isinstance(choice["room"],str):
        raise ValueError("room must be a string")
    return choice


class MappingTeacher(Teacher):
    def json_request(self, system, context, images):
        request_hash=digest({"protocol":"mapping_teacher_v2","system":system,"context":context,
                             "model":self.model,"images":[file_digest(p) for p in images]})
        cache=self.cache/f"{request_hash}.json"
        if cache.is_file():
            return read_json(cache)
        if self.mode=="replay":
            raise TeacherError("mapping replay miss")
        call=self.reserve(request_hash)
        start=perf_counter();summary={"event":"response","id":call,"request":request_hash,"status":"failed"}
        try:
            content=[{"type":"text","text":json.dumps(context,ensure_ascii=False)}]
            for path in images:
                path=Path(path)
                content.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+
                                base64.b64encode(path.read_bytes()).decode()}})
            body={"model":self.model,"max_completion_tokens":self.cfg["max_output_tokens"],
                  "response_format":{"type":"json_object"},"messages":[{"role":"system","content":system},
                    {"role":"user","content":content}]}
            req=urllib.request.Request(self.base.rstrip("/")+"/chat/completions",data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json","Authorization":f"Bearer {self.key}"})
            with urllib.request.urlopen(req,timeout=self.cfg["timeout_s"]) as response:
                raw=json.load(response)
            result=json.loads(raw["choices"][0]["message"]["content"])
            if not isinstance(result,dict):
                raise ValueError("JSON result must be an object")
            summary.update(status="ok",usage=raw.get("usage"),model=raw.get("model",self.model))
            write_json(cache,result)
            return result
        finally:
            summary["seconds"]=perf_counter()-start
            append_jsonl(self.ledger,summary)
