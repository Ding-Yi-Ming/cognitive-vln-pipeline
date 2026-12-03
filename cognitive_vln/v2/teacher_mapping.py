"""Shared prompts and a budgeted JSON GPT client for mapping and final review."""
import base64
import json
from pathlib import Path
from time import perf_counter
import urllib.request

from ..io import append_jsonl, digest, file_digest, write_json, read_json
from ..pipeline.teacher import Teacher, TeacherError

MAPPING_PROMPT = """You are a mapping Teacher for a reusable indoor navigation evidence map.
You have the current instruction, actual pose and executed history, four labelled RGB views
(or front when only one exists), and sensor-verified motion options with estimated unobserved
frontier gain, and a live sensor-only occupancy preview. Unknown is NOT a wall and is NOT confirmed free. Never invent geometry or
claim you reached a place that was not observed. Do not use benchmark goals or reference paths.
During TASK: first follow the instruction; among equally suitable safe routes prefer one that
reveals a new doorway, side passage, room or unexplored frontier. Avoid gratuitous detours.
Mark stop=true only when the instruction is completed. The collector then enters EXPLORE;
this is a separate mapping phase and does not change the recorded task result.
During EXPLORE: seek unexplored connected rooms, passage ends, corners and viewpoints.
Prioritize safe moves that expose unknown space and tie it to the current connected map;
backtrack through observed free space to reach a promising frontier when necessary.
Do not repeatedly circle the same view. Never enter a closed door, furniture or an unsafe
candidate. If no safe progress is possible, say why with end=true; the sensor-only frontier/convergence monitor
checks whether current evidence supports stopping. Actual total environmental coverage is unknown.
Do not claim all real rooms or all traversable space have been explored. If a doorway is uncertain, look/approach
from a safe side; do not mark it traversable based on appearance alone.
At every decision annotate distinctive visible objects, room/doorway, relative position,
and uncertainty. Use only visible evidence. Select one allowed yaw and integer forward-step
count. To collect a new observation without translating, select a listed scan_yaws angle and steps=0. Do not scan repeatedly at the same pose. Output a JSON object: yaw, steps, room, cues (view-name -> list of visible descriptions),
reason, uncertainty (list); or stop:true (TASK only) or end:true (unresolved/no safe progress).
Do not add unsupported claims. Controller owns all geometry, collision and execution checks."""

REVIEW_PROMPT = """You are the final indoor evidence-map reviewer. Review the COMPLETE
sensor-derived map, all indexed observation contact sheets and the supplied geometry audit.
This is a reusable scene map, not a task-answer list. Identify observed unresolved frontiers, possible unexplored openings, questionable
room/door connections, duplicated objects, ambiguous landmark names and every isolated
or unverified region. Use only supplied frame/view references. Unknown is not a wall or free:
request a real revisit via a known node if evidence is insufficient. Do not redraw walls,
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
    if not isinstance(choice,dict):
        raise ValueError("teacher choice must be an object")
    if any(k in choice and type(choice[k]) is not bool for k in ("stop","end")):
        raise ValueError("stop and end must be JSON booleans")
    if choice.get("stop") and choice.get("end"):
        raise ValueError("choose stop or end, not both")
    if choice.get("stop"):
        if request["phase"]!="TASK":
            raise ValueError("STOP is reserved for the task phase")
    elif not choice.get("end"):
        yaw,count=choice.get("yaw"),choice.get("steps")
        if type(yaw)!=int or type(count)!=int or not ((count==0 and yaw in request.get("scan_yaws",[])) or 1<=count<=request["max_forward_steps_by_yaw"].get(f"{yaw:+d}",0)):
            raise ValueError("invalid or unsafe mapping action")
    if not isinstance(choice.get("cues",{}),dict):
        raise ValueError("cues must map view names to descriptions")
    for view,values in choice.get("cues",{}).items():
        if view not in request["views"] or not isinstance(values,list) or any(not isinstance(v,str) for v in values):
            raise ValueError("unbound semantic cue")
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
