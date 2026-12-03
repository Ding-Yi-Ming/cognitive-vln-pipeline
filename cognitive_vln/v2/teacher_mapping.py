"""Shared prompts and a budgeted JSON GPT client for mapping and final review."""
import base64
import json
from pathlib import Path
from time import perf_counter
import urllib.request

from ..io import append_jsonl, digest, file_digest, write_json, read_json
from ..pipeline.teacher import Teacher, TeacherError

MAPPING_PROMPT = """You are a navigation Teacher building a reusable indoor evidence map during
a fixed sequence of randomly assigned navigation tasks. Do not select, replace or reorder tasks.
You receive the instruction, actual pose/history, RGB-D-derived safe options, acquired map and
frontier hints. Never use benchmark goals, reference routes or the official map.
HEIGHT-AWARE GEOMETRY: the map is partitioned into measured height layers, not
necessarily whole architectural floors. Read the current XYZ and layer ID. Two
areas at identical XZ but different elevations are different locations. A visible
upper landing or lower floor is not reachable just because its projection overlaps
the current map. Only measured floor support and real successful movement certify
connections; stairs/slopes may span several layers. Observe an actual staircase
and its landing from safe viewpoints. Explore only when the controller offers a
safe action; never leap, assume a step is safe, or invent a cross-layer shortcut.
Treat sensor dropouts as UNKNOWN, not as walls or new walkable floor.
NON-TRAVERSABLE SURFACES: explicitly distinguish a swimming pool, water,
an abrupt drop-off or a void from walls, ordinary occlusion and unseen rooms.
A swimming pool interior is not walkable floor even when it looks like an open
space or the depth ray continues through it. Never enter water or step over a
drop to investigate it. Observe from safe dry ground; visible pool rims, stairs,
and surrounding walkways must remain separate. For a genuinely visible hazard,
include optional hazards:[{"category":"swimming_pool","view":"front",
"polygon":[[0.23,0.45],[0.72,0.45],[0.78,0.90],[0.18,0.90]]}].
Allowed categories: swimming_pool, water, drop_off, void. Coordinates must be
normalized [x,y] inside the actual individual labelled RGB image, excluding
mosaic text/borders, and the polygon must tightly enclose ONLY visible water or
the unsafe surface. Do not copy the example coordinates. Do not outline dry
poolside floor, stairs, doors, railings, or unseen space. If more than one view
exists, use the exact supplied current or survey view label. Gather confirmation
from genuinely different safe viewpoints; the program projects valid measured
RGB-D points and requires independent stations before certifying cells. Invalid
depth remains unknown; a visual-only hazard report is retained but cannot invent
map coordinates. Do not label ordinary gaps, missing depth, or stairs as hazards
merely to remove frontiers. When a confirmed hazard is mapped, do not pursue its
interior as an opening; continue exploring surrounding walkable boundaries.
TASK: complete the instruction while acquiring useful observations of the route, its rooms,
corridors, side views and openings. Prefer equally suitable routes revealing new evidence.
Do not deliberately repeat well-observed viewpoints. The controller proposes evidence-driven
survey_yaws; request survey:true for useful novel directions. No blind 360-degree scans.
Geometry and a separate detector catalogue ordinary visible objects automatically. Do not
repeat the same room/landmark inventory every decision. When entering a new or uncertain
room, provide room as a conventional short function/type (e.g. theater room, bedroom).
If the function cannot be determined, use room:"room" or "area" and room_features:["sofa","television"]
with one to three short actually visible objects or visual features. Never use left/right,
entrance orientation, adjacent rooms or verbose scene descriptions as a room identity.
Do not force a specific function based on the task instruction. Cues are short object category names only for missed objects, ambiguous openings
or corrections; distinguishing attributes are handled once at final review. survey_cues refer only to actual labelled survey frames.
Do not write independent semantic memories, task-specific plans, hidden facts or geometry.
Normal live safety observations are always allowed.
For ALL BUT THE LAST task, determine the LOCAL region yourself from the acquired map,
yellow original task route, labelled frontier positions, room/corridor observations and real
RGB-D views. A local region means the rooms, corridors and space actually covered by the
original navigation task, bounded by observed walls and recognisable portals, NOT a
fixed distance or area fraction. Distances to the original route are advisory only: a far
corner of the same room is still local; a nearby gap across a doorway into a separate area
may be outside the task region. Do not expand the scope merely because you made a mapping detour. Inspect nearby occluded patches and ambiguous boundaries within the
observed room/corridor. If there is a recognizable OPEN DOOR or passage and its continuation
is visibly another room/area, record the doorway and visible continuation, but defer entering
or following it solely for mapping. This is a legitimate boundary of the current task region,
NOT a wall. When unclear whether a nearby blank patch is a wall, cavity, or opening, inspect it
from a safe local viewpoint. Do not chase every visible exit into another region.
On task completion output stop:true immediately; this records the exact task endpoint.
For a nonfinal task, optionally include explore_after_stop:true ONLY when useful nearby
interior gaps or ambiguous local boundaries remain. You may end without extra actions
when there are no remaining local gaps or the remaining frontier is a visible continuation
that you explicitly defer. If a local gap cannot safely be resolved, say local_blocked:true
with a specific reason; retain the unresolved evidence for the final global pass.
POST_TASK with exploration_scope=local_region: inspect the original task's rooms/corridors
until their internal gaps are resolved. You decide spatial membership from the real map
and observations, not a radius; safe movement is allowed even far from the route. Every
movement for local mapping must include local_intent: "fill_nearby_gap", "inspect_ambiguous_boundary", or
"return_to_local_gap". Do not move across a clearly observed portal solely to explore its
continuation; record its cues and defer the matching frontier where available. Use
deferred_frontiers: [{"id": one of the supplied frontier IDs, "reason": visual explanation}]
for legitimate visible boundary/remote frontier deferrals. Use the complete frontier
catalog (map labels F1, F2, etc.) to distinguish an internal gap from a different area.
When ending local exploration, account for each remaining offered frontier: explicitly
defer only those outside the original task region, explaining which observed portal or
room/route evidence supports this. Internal gaps require inspection, or a specific
local_blocked reason if unsafe. Distance alone is never a valid reason to defer. Include view (a current camera
label or actual survey label) when the visual cue is available. Do not defer a genuine
nearby blank patch merely to finish early. This records evidence, never marks unknown as
complete. End:true when the nearby region is sufficiently observed; local_blocked:true
and a reason are required to finish with unresolved in-scope gaps that cannot be addressed.
LAST task: finish the navigation instruction normally. The controller then starts a
separate global_completion pass from the actual endpoint even if the task failed or you
did not request exploration. In POST_TASK with exploration_scope=global_completion, no
local semantic boundary applies. Review the accumulated map and deferred openings from all tasks;
return through known connected space to remaining reachable unexplored openings,
resolve ambiguous gaps, and connect genuinely traversable regions. Newly revealed gaps are
also targets. Do not stop merely because the last task's local region is complete.
GLOBAL FRONTIER WORKFLOW:
1. Choose one stable frontier ID. Prefer uninspected/well-supported openings, stairs,
   and nearby informative boundaries over repeated inspection of the same wall.
   F1/F2 are present-image labels only; the ID, floor_id and history persist.
2. Use known_frontier_routes: if a target has a next_action and is not at_approach,
   output frontier_id:<its supplied ID>, follow_frontier_route:true. The controller
   executes just the next depth-guarded step and recalculates the route. Continue
   with that target until its approach is reached, evidence changes, or it is blocked.
   Do not steer directly toward a distant center through walls or across floors.
3. At the known approach, inspect actual RGB and the available survey/scan directions.
   Associate each inspection or exploratory yaw/steps with frontier_id. Prefer a
   genuinely different viewpoint when recent_attempts show the same pose/direction
   failed. A collision or depth_guard means that particular approach is unsafe,
   not that the unexplored region is a wall. Reassess and try another supported
   approach or select a different unresolved target; do not endlessly retry.
4. Distinguish observed portals/staircases, occluded interior gaps, solid physical
   barriers, and sensor dropout in reason using short factual language. An enclosed
   subwidth unknown cell is not a navigable doorway, but remains unknown evidence.
   GPT cannot delete, close, relabel or certify a frontier. If a remote layer has
   no known route, do not assume connection or teleport; investigate a genuine
   intervening opening. Disconnected visited locations remain a global blocker.
5. If all safe candidate actions are exhausted without resolving gaps, report
   blocked:true with specific frontier IDs, layer and evidence limitations; never
   mark a map complete merely to meet an action or call budget.
End:true is permitted only when global_geometry_ready is true AND you find no further
unresolved reachable or visually indicated area. If evidence remains incomplete but you
cannot safely progress, output end:true, blocked:true and a specific reason (this is NOT
completion). Never claim full coverage without evidence. The global sweep has a separate
finite action cap, and no minimum number of actions; all task metrics stop at task_end_step.
Unknown is neither a wall nor confirmed free. Never invent geometry or connect across walls.
No teleportation or official pathfinder queries. Use safe listed yaw/step or scan_yaws
options, and controller-valid survey:true. Optional deferred_frontiers and semantic cues
must refer to the supplied current evidence. Output one JSON object: yaw, steps, room, optional room_features,
cues, reason, uncertainty, optional survey_cues/deferred_frontiers/local_intent;
or survey:true; or frontier_id with follow_frontier_route:true (GLOBAL POST_TASK only,
no manually supplied yaw/steps); or stop:true (TASK), explore_after_stop:true/false;
or end:true (unresolved TASK / finish LOCAL / finish GLOBAL), with blocked:true and a
reason if GLOBAL is incomplete. Optional frontier_id associates an actual survey, scan
or movement with a supplied unresolved boundary. Keep room and object semantics atomic:
"stairs", "landing", "corridor", "room" are types, not directional descriptions."""

REVIEW_PROMPT = """You are an evidence-grounded semantic reviewer of a reusable indoor map.
Geometry, topology, region partitions, detector instances and reachable approaches have already
been calculated by programs. Never redraw occupancy, change positions, or infer connections.
Use the complete sensor map/audit and selected representative real images with their view IDs.
Height-layer panels are separate slices of the actual acquired 3-D evidence.
Orange cells are confirmed non-traversable hazard surfaces (including water and
drops); amber cells are suspected, not verified. Do not label them as walkable
regions or object approach points. Visual-only hazards are evidence, not geometry. Do not
merge regions merely because they overlap in XZ or share a category. Label recognizable
stairs and landings individually; physical cross-layer links are program-derived.
Return structured semantic facts in the supplied schema. Review EVERY region with a supplied
view, even if its provisional label seems correct. Use a short conventional room category
based on actual visual evidence (e.g. theater room, bathroom, living room). Never use the
navigation instruction or official labels as evidence. If its purpose cannot be identified,
use category "room", "area" or "space", status "uncertain", with one to three actually observed interior object
or visual-feature noun phrases (e.g. ["sofa","television"], ["red wallpaper"]).
The program creates the display name; do not output label or description. No position words,
neighboring-room references or entrance directions in names/features. Do not guess function.
For known types, omit redundant features; only add features that distinguish similar regions.
For objects, verify/correct uncertain detector instances and add actually visible missed
objects (including small accessories) using exact normalized image pins. Use short object
category names (program derives name), up to three short synonyms and up to three observed useful distinguishing attributes
(e.g. color:white, shape:curved, size:long, content:mermaid). When multiple instances share a category,
review their distinct shapes, lengths, colors and evidence independently (e.g. a long straight sofa
versus a curved sofa); never copy an attribute from a different instance. Do not repeat already well recorded objects.
For existing objects, cite their supplied evidence. For navigation-critical objects, optionally
provide approach_pins: up to six visibly free FLOOR pixels with precise object-relative
kinds (front, behind, left_side, right_side, foot_of_bed, head_of_bed, threshold, inside,
outside). Use only if the side or position is distinguishable in the SAME evidence view;
do not guess, mark furniture pixels, or use task-specific targets. The program checks depth,
floor and connectivity, and may discard unsupported pins. Do not use labels as geometry.
Distances, directions, membership,
reachability and paths are program-derived. Do not output independent semantic memories,
long scene descriptions, spatial route advice or invented geometry. Semantic uncertainty
about a room function is allowed, but every visually reviewed room must have a meaningful
category or observed features. Request geometry revisits only for visually supported
unresolved openings or contradictory traversability, with actual existing node IDs and
view references. An unresolved geometry revisit is blocking.
No benchmark goals, reference routes, evaluation instructions, or official map are supplied.
Return only JSON with region_updates, entity_updates, new_entities, relations and
revisit_requests. Use empty objects/lists when no update is needed except required region reviews."""


def validate_action(choice, request):
    if request.get("phase") not in {"TASK","POST_TASK"}:
        raise ValueError("invalid mapping phase")
    if not isinstance(choice,dict):
        raise ValueError("teacher choice must be an object")
    if any(k in choice and type(choice[k]) is not bool for k in ("stop","end","survey","explore_after_stop","blocked","local_blocked","follow_frontier_route")):
        raise ValueError("phase/action flags must be JSON booleans")
    if sum(bool(choice.get(k)) for k in ("stop","end","survey"))>1:
        raise ValueError("choose just one of STOP, END or SURVEY")
    if "explore_after_stop" in choice and not choice.get("stop"):
        raise ValueError("post-task exploration can only be requested with task STOP")
    from .hazards import validate_hazard_marks
    validate_hazard_marks(choice.get("hazards",[]),set(request["views"])|set((request.get("route_survey") or {}).get("frames",{})))
    scope=request.get("exploration_scope")
    if "frontier_id" in choice:
        if not isinstance(choice["frontier_id"],str) or choice["frontier_id"] not in {
                row["id"] for row in request.get("frontier_catalog",[])}:
            raise ValueError("frontier_id must name a currently offered boundary")
    if choice.get("follow_frontier_route"):
        if request["phase"]!="POST_TASK" or scope!="global_completion" or any(
                k in choice for k in ("yaw","steps")) or any(choice.get(k) for k in ("stop","end","survey")):
            raise ValueError("follow_frontier_route is a separate global route action")
        route=next((r for r in request.get("known_frontier_routes",[])
                    if r["id"]==choice.get("frontier_id")),None)
        if not route or not route.get("next_action"):
            raise ValueError("no safe next known-path action for this frontier; inspect or choose another")
        choice={**choice,**route["next_action"]}
    if choice.get("blocked") and (scope!="global_completion" or request["phase"]!="POST_TASK" or not choice.get("end")):
        raise ValueError("blocked is reserved for ending an incomplete global pass")
    if request["phase"]=="POST_TASK" and scope=="global_completion" and choice.get("end"):
        if not request.get("global_geometry_ready") and not choice.get("blocked"):
            raise ValueError("global gaps remain; continue or explicitly report why safe progress is blocked")
        if choice.get("blocked") and (not isinstance(choice.get("reason"),str) or not choice["reason"].strip()):
            raise ValueError("blocked global pass requires a specific reason")
    if choice.get("local_blocked") and (scope!="local_region" or not (
            choice.get("stop") or request["phase"]=="POST_TASK" and choice.get("end")) or
            not isinstance(choice.get("reason"),str) or not choice["reason"].strip()):
        raise ValueError("local_blocked requires a terminal local decision and specific reason")
    if "deferred_frontiers" in choice:
        rows=choice["deferred_frontiers"]
        ids={row["id"] for row in request.get("frontier_catalog",[])}
        if scope=="global_completion" and request["phase"]=="POST_TASK":
            raise ValueError("the final global pass cannot defer frontiers to another task")
        if not isinstance(rows,list) or any(not isinstance(row,dict) or row.get("id") not in ids or
                not isinstance(row.get("reason"),str) or not row["reason"].strip() for row in rows):
            raise ValueError("deferred frontiers must refer to offered evidence and explain the boundary")
        labels=set(request["views"])|set((request.get("route_survey") or {}).get("frames",{}))
        if any("view" in row and row["view"] not in labels for row in rows):
            raise ValueError("deferred frontier visual label is not an acquired view")
    if scope=="local_region":
        deferred={row["id"] for row in choice.get("deferred_frontiers",[])}
        pending={row["id"] for row in request.get("local_frontier_candidates",[])}-deferred
        ending_local=(choice.get("stop") and not choice.get("explore_after_stop")
                      and request.get("post_task_available") or request["phase"]=="POST_TASK" and choice.get("end"))
        if pending and ending_local and not choice.get("local_blocked"):
            raise ValueError("local gaps remain: continue, defer a visibly onward boundary, or report a specific blockage")
    if (request["phase"]=="POST_TASK" and scope=="local_region" and not any(choice.get(k) for k in ("stop","end","survey"))
            and choice.get("steps",0)>0 and choice.get("local_intent") not in
            {"fill_nearby_gap","inspect_ambiguous_boundary","return_to_local_gap"}):
        raise ValueError("local movement must target a nearby unresolved gap, not a new region")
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
    from ..v3.semantic_atoms import atom, region_fields
    if not isinstance(choice.get("cues",{}),dict):
        raise ValueError("cues must map view names to descriptions")
    for view,values in choice.get("cues",{}).items():
        if view not in request["views"] or not isinstance(values,list) or any(not atom(v) for v in values):
            raise ValueError("unbound semantic cue")
    if not isinstance(choice.get("survey_cues",{}),dict):
        raise ValueError("survey_cues must map actual survey labels to descriptions")
    for view,values in choice.get("survey_cues",{}).items():
        if view not in (request.get("route_survey") or {}).get("frames",{}) or not isinstance(values,list) or any(not atom(v) for v in values):
            raise ValueError("unbound survey cue")
    if "memory_cues" in choice or "survey_memory_cues" in choice:
        raise ValueError("independent semantic memories are not part of the atomic map")
    if "room" in choice and choice["room"]:
        region_fields(choice["room"], choice.get("room_features", []))
    elif choice.get("room_features"):
        raise ValueError("room features require a room category")
    if "room" in choice and not isinstance(choice["room"], str):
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
