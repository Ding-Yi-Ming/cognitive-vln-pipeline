"""Shared prompts and a budgeted JSON GPT client for mapping and final review."""
import base64
import json
from pathlib import Path
from time import perf_counter
import urllib.request

from ..io import append_jsonl, digest, file_digest, write_json, read_json
from ..pipeline.teacher import Teacher, TeacherError

MAPPING_PROMPT = """You are a navigation Teacher building a reusable indoor evidence map incidentally
while executing the CURRENT original navigation instruction. Completing that instruction is your primary objective.
You have labelled RGB views, executed history, pose, depth-checked motion options and a sensor-only
occupancy preview with estimated frontier gain. Never use benchmark goals or reference routes.
When multiple safe actions make comparable progress toward the instructed goal, prefer the one
that reveals an unfamiliar doorway, room, side passage or useful viewpoint rather than repeating
an already well-observed route. Do not navigate with tunnel vision. Observe both sides and behind at the start, and along the
route, especially at doorways, intersections, turns and room transitions. The controller obtains
real 360-degree surveys by turning the official forward camera; the four labelled images show
actual directions from the same survey pose. Use them to identify side doors, passages, room
layout, and landmarks even if they are not the destination. When survey_available is true,
request {"survey":true} at an important new viewpoint (e.g. a doorway or junction) that needs
surrounding evidence. Use survey_cues (front/left/back/right -> visible descriptions) to describe
the actual labelled survey; regular cues refer only to the current camera views. Do not take
unrelated translational detours or prolong a completed task. Scans count against the same action
budget; prioritize task progress when the remaining budget is tight.
When the instruction is complete, output stop:true immediately. There is no post-STOP exploration.
If you cannot make safe task progress, report end:true and explain uncertainty.
Unknown is neither a wall nor confirmed free. Never invent geometry or assert an opening is
traversable based only on appearance. Never enter a blocked door or furniture. The controller
checks executed geometry and accumulates RGB-D from your ordinary actions. Give concise
visible semantic cues, room/passages, relative positions and uncertainty at each decision.
Output one JSON object with yaw, steps, room, cues (view-name -> visible descriptions), reason,
uncertainty (list), optional survey_cues; or survey:true (when available), or stop:true (task completed), or end:true (unresolved). Use a listed safe yaw
and integer forward-step count, or a listed scan_yaws angle with steps=0. Avoid repeated scans.
Review requests and frontier gain are secondary hints; never override the navigation instruction.
Do not claim complete environmental coverage; only actual observations establish map evidence."""

REVIEW_PROMPT = """You are the final indoor evidence-map reviewer. Review the COMPLETE
sensor-derived map, all indexed observation contact sheets and the supplied geometry audit.
This is a reusable scene map, not a task-answer list. Identify observed unresolved frontiers, possible unexplored openings, questionable
room/door connections, duplicated objects, ambiguous landmark names and every isolated
or unverified region. Use only supplied frame/view references. Unknown is not a wall or free:
request additional observation near a known node during a later genuine navigation task if evidence is insufficient. Do not redraw walls,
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
    if request.get("phase")!="TASK":
        raise ValueError("only genuine navigation task decisions are allowed")
    if not isinstance(choice,dict):
        raise ValueError("teacher choice must be an object")
    if any(k in choice and type(choice[k]) is not bool for k in ("stop","end","survey")):
        raise ValueError("stop and end must be JSON booleans")
    if sum(bool(choice.get(k)) for k in ("stop","end","survey"))>1:
        raise ValueError("choose just one of STOP, END or SURVEY")
    if choice.get("stop"):
        if request["phase"]!="TASK":
            raise ValueError("STOP is reserved for the task phase")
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
