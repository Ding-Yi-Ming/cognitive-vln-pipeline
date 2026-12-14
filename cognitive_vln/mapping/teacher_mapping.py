"""Shared prompts and a budgeted JSON GPT client for mapping and final review."""
import base64
import fcntl
import json
from pathlib import Path
from time import perf_counter, sleep
import urllib.error
import urllib.request

from ..io import append_jsonl, digest, file_digest, write_json, read_json
from ..pipeline.teacher import Teacher, TeacherError
from ..performance import record_gpt, utc_now

SEMANTIC_MAP_ANNOTATION_GUIDE = """OUR GOAL: build a reusable, atomic, decision-oriented evidence map for a very
small on-device navigation model. GPT is available during offline mapping only. Later the
small model must understand new English navigation instructions, select a reachable
waypoint, and decide when to STOP using compact map evidence, without asking GPT again.
A good map saves the small model from having to rediscover what a place is, where objects
belong, and which areas are connected. Success means sufficient, accurate and concise
evidence, NOT the maximum number of labels. The same map must work for future tasks you
have not seen. Do not write task-specific routes, directions, explanations or conclusions.

ANNOTATION CONTRACT — assign each fact to ONE appropriate layer:
1. REGIONS: one spatially coherent room or distinct functional zone per region, identified
   by a short, meaningful category that you choose independently from an open vocabulary,
   based on the actual visual and spatial evidence. Categories include but are not limited
   to kitchen, bedroom, living room, dining area, hallway, stairs and landing. These are
   illustrative examples, NOT a fixed taxonomy or a whitelist. You may introduce other
   appropriate room or functional-area categories; never force a region into an example
   category. Do not merge separate rooms merely because they share a category;
   do not split a room just because it contains several objects. Never use catch-all names
   such as "mixed functional area" or "mixed-use zone" to hide several distinct places.
   Distinguish open-plan
   kitchen and dining zones when actual geometry and imagery support the boundary.
   The region name is ALWAYS the shortest conventional functional category, not a
   description. Do not append appearance, color, size, material, furnishings, decoration,
   location, neighboring rooms or other modifiers. A multiword conventional type like
   living room or home office is valid. For example use bedroom, not luxurious bedroom
   with a four-poster bed; use bathroom, not small bathroom beside the entrance.
   Put only useful observed distinctions in a separate features array (up to 3).
   If the function is unclear, use just room/area/space as category with 1–3 observed
   features in that separate array. Two distinct rooms may have exactly the same
   category name; the program assigns unique region IDs. Do not invent labels or
   infer function from a future navigation instruction.
2. GEOMETRY AND CONNECTIONS: walls, floors, ceilings, doors/doorways, stairs, railings,
   glass partitions and other building structures describe boundaries or transitions.
   Region adjacency, safe paths and elevation connectors come from measured geometry;
   they must not appear again as ordinary objects or create object approach points.
   Use dedicated geometry, frontier and hazard fields for actual unresolved boundaries.
3. OBJECTS: retain individual, visually identifiable physical objects that could help
   recognize a place, distinguish instances, serve as a landmark or be a future navigation
   target. This includes small independent objects (e.g. a tissue box, vase, book,
   coffee machine), not just large furniture. Choose the shortest accurate English
   object noun phrase. Prefer stable visible types over room-specific or purpose-specific
   subtypes (cabinet rather than kitchen cabinet; box rather than instrument case).
   Do not infer a subtype from appearance alone. Do not create broad scene tags (home interior, indoor scene,
   kitchen furniture), surface/material tags (kitchen floor, marble, red carpet),
   or object-part fragments that merely repeat a known object. Do not invent a label
   for an object not actually visible. Do not limit annotation to the current task.
4. ATTRIBUTES: a color, material, texture, shape, size or room detail is not a separate
   object. Keep an observed attribute only when it helps distinguish real instances
   or otherwise important similar places. Use category sofa for both straight and curved
   sofas; record shape only as an attribute of the corresponding actual instance.
   A clearly observed small object is not redundant simply because it belongs to a room.

EXAMPLES (illustrative, not a fixed vocabulary and not claims about the supplied scene):
For an ordinary kitchen, annotate room = "kitchen"; objects = refrigerator, sink,
microwave, chair, kettle, tissue box (only those actually visible). Do NOT add
"kitchen wall", "kitchen floor", "white painted wall", "glass partition" or "home interior".
For a bedroom with a bed and two different chairs, annotate bedroom, bed, chair;
the two physical chairs retain distinct instance IDs after sensor association.
Do not use "blue chair" and "wooden chair" as extra categories. If the actual
difference matters, record observed color/material per instance.
For an unknown-purpose room with a distinctive sofa and TV, use category "room",
features ["sofa", "television"], while the actual sofa and TV remain localized object
instances. The display name must remain exactly "room". For a known theater room,
use category "theater room"; do not repeat its ordinary furniture in features.
Use real frame/view evidence for every annotation. When uncertain, say so; never guess.
The program computes coordinates, reachability and paths. You supply accurate semantics.
"""

MAPPING_PROMPT = """You are a navigation Teacher building a reusable indoor evidence map during
a fixed sequence of randomly assigned navigation tasks. Do not select, replace or reorder tasks.
You receive the instruction, actual pose/history, RGB-D-derived safe options, acquired map and
frontier hints. Never use benchmark goals, reference routes or the official map.
""" + SEMANTIC_MAP_ANNOTATION_GUIDE + """
HEIGHT-AWARE GEOMETRY: the map is partitioned into measured height layers, not
necessarily whole architectural floors. Read the current XYZ and layer ID. Two
areas at identical XZ but different elevations are different locations. A visible
upper landing or lower floor is not reachable just because its projection overlaps
the current map. Only measured floor support and real successful movement certify
connections; stairs/slopes may span several layers. Observe an actual staircase
and its landing from safe viewpoints. Explore only when the controller offers a
safe action; never leap, assume a step is safe, or invent a cross-layer shortcut.
R2R-CE uses MOVE_FORWARD (0.25 m) and 15-degree turns on stairs too. The
observed_elevation_steps entries are program-checked one-step ground transitions
with predicted rise_m (positive=up, negative=down). If the instruction says to
go upstairs/downstairs, select the offered waypoint or matching yaw with steps:1.
Habitat adjusts actual Y during forward motion; never output a climb action or
a target height. Do not annotate ordinary stair risers as water/drop hazards.
The controller rechecks the next tread after each step and records actual XYZ.
Treat a large contiguous zero-depth patch on the ground, anchored to actual
measured ground, as directly blocked throughout its visible ground footprint.
The program projects it into the non-traversable map in one view; no GPT vote or
extra exploration is needed. Dark RGB with valid depth remains usable. A small
patch uses contour or distinct-position evidence; missing walls, sky and ceiling,
unseen space and unanchored darkness are not ground regions. Actual continuous
ground, a supported tread or walked evidence takes precedence. Do not enter the
blocked region to test it or close a real doorway merely because a distant view
is black.
Do not spend task actions trying to reconstruct unavailable surfaces. The program
retains valid range/ground/motion evidence even when part of an image is missing.
Suspended frontier IDs repeatedly produced no local evidence and are intentionally
not offered; ignore them unless the program offers them again after new evidence.
For a task, use actual visible cues and verified routes past a missing surface;
do not claim a visually hidden landmark or move onto unknown ground.
BOUNDARIES: the program fuses RGB-D, 360-degree range returns, floor support,
robot clearance and motion feedback into a single traversability map. Green =
traversable, dark = blocked, gray = unknown. Do not classify ordinary walls,
furniture or steps, or redraw the map. Never enter unknown or blocked cells.
Capture does not run a live SAM safety detector. Geometry already handles
large black zero-depth patches and measured support losses; do not routinely
classify those patches or search for water labels. As a visual safety fallback,
mark unmistakable water surfaces or floor-reaching glass in the actual current
or surveyed simulator RGB only, including level water that can have depth
returns. Do not mark a carpet, dry reflective floor, mirror or glass tabletop
as water. Never use supplementary historical photos as geometry evidence.
Only the observed polygon may be marked. Do not revisit a confirmed or
unresolved static water footprint merely to accumulate votes. Treat large unrecognizable near-black scan holes as blocked wherever the controller has a visible local footprint. Do not assign a water label or request repeated inspection simply because a black patch has no class. Reliable measured floor or supported treads are not black scan holes; unseen extent stays unknown. Optional hazards are normalized polygons
tightly covering the visible unsafe surface: [{"category":"swimming_pool",
"view":"front","polygon":[[0.23,0.45],[0.72,0.45],[0.78,0.90],[0.18,0.90]]}].
Do not copy the example coordinates. Allowed categories: swimming_pool, water,
drop_off, void, glass. Use actual current/survey view names. Do not enclose dry
floor, openings or unseen areas. A distant or raised window, mirror, glazed
surface behind an opening, or the foreground jamb of another doorway is NOT
a floor-reaching glass barrier. Mark glass only if its visible lower edge
and both sides belong to the SAME floor-reaching obstacle. Do not connect
unrelated foreground and background depth returns or label a window as a
glass door. Program geometry and independent observations must support the
boundary; no reliable measured structure means unknown.
If the controller already has a safe route, use it rather than reclassifying
its boundary. Never deliberately collide or enter a hazard to verify it.
DESTINATION NAVIGATION (all phases): navigation_targets lists exact sensor-confirmed,
connected waypoint IDs P1/P2/... and frontier approach IDs F1/F2/... with XYZ, floor
and known_path_distance_m. Prefer output navigate_to:"P3" or navigate_to:"F2" (use
an actual offered ID) instead of repeatedly asking for yaw/steps. The program plans
and executes the entire safe route, continuously collects evidence, replans after
new measurements, and returns at the destination or an unresolved blockage.
The target ID is from this decision's catalogue, never invented or raw coordinates.
The frontier marker denotes the nearby boundary; its supplied target position is
the safe approach, NOT a point inside unknown space. For TASK, choose the next
semantically relevant waypoint near the requested landmark/turn/goal; do not
overshoot an instruction milestone. Only GPT decides task STOP, not the navigator.
For local mapping choose a target in the original task region and specify local_intent.
If no connected destination advances the task, use offered safe yaw/steps or a scan
to acquire new evidence. Do not repeatedly select an unreachable target.
TASK: build the map of the task's rooms and corridors WHILE executing the instruction,
rather than rushing to the endpoint and mapping everything afterward. A full surrounding
RGB-D/range observation is fused before each physical forward action, including steps within
a navigate_to macro. The controller checks residual visible gaps at each pose and performs
useful in-place inspections automatically before moving on; route_station_check describes
the latest evidence, not proof of complete coverage. Prefer equally suitable task routes
that reveal the whole local room/corridor. If a useful visible gap remains, request
survey:true from the offered survey_yaws or choose a safe instruction-compatible viewpoint.
Do not deliberately repeat already observed views or enter an unrelated room solely to map.
Never convert sensor dropout or an occluded patch to free space. Gaps that require a detour
or another viewpoint can be addressed in the local post-task pass. Do not call GPT at every
primitive step; one selected destination still executes a complete safe route.
SEMANTIC DISCOVERY DURING ACQUISITION:
Offline SAM 3.1 uses an independently configured indoor object vocabulary by default.
Your task is to discover actual room functions and provide visible navigation cues.
The cues are not automatically detector classes or independent object records in fixed mode.
Only an explicitly enabled visual-cue expansion ablation may extend the configured classes.
When entering a new room or seeing an uncertain room, output its short room category and
optional distinguishing room_features using the annotation contract above. When seeing
a new object category or a genuinely distinct object instance at a new viewpoint, output
the canonical object noun in cues, keyed by the actual view that shows it. For survey images
use survey_cues keyed by their actual supplied labels. Include missed and unusual small
objects when visible, even when unrelated to the current instruction. Do not repeat an
entire unchanged inventory every decision or relabel a single item with synonyms.
For example, if the front image actually shows a refrigerator, sink and tissue box:
room:"kitchen", room_features:[], cues:{"front":["refrigerator","sink","tissue box"]}.
Do not enter walls, doors, stairs, materials, surface patterns, room names or descriptive
phrases in cues. Record the fact of an opening or hazard via the existing dedicated
fields, not by inventing a separate object. Object attributes are reviewed once using
actual instance evidence after RGB-D localization. Never infer annotation from the
navigation instruction: it is for movement, not evidence that an object exists.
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
On instruction completion output stop:true immediately; the controller has already
inspected the surrounding endpoint before requesting this decision. This records the exact
task endpoint. For a nonfinal task, local mapping should already be largely complete.
When local_review_required is true the controller always starts a separate GPT
local mapping review, independent of task STOP or task outcome. STOP still records the
exact task endpoint. Include explore_after_stop:true if useful nearby interior gaps or ambiguous local
boundaries remain and safe observations/movement could resolve them. If all in-scope
gaps are resolved, output explore_after_stop:false; do not start redundant free exploration.
Explicitly defer a visibly onward boundary outside the original task region before ending. If a local gap cannot safely be resolved, say local_blocked:true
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
MAPPING LOOP RECOVERY (all phases):
If mapping_loop_recovery is present, the controller detected repeated actions,
revisits or an in-place stall without meaningful new sensor evidence. Review the
actual recent XYZ, attempted actions, current images, map and instruction. Select
a different offered safe action/approach that escapes the loop, or end honestly
with the applicable unresolved/blocked result. Do not repeat the failed action
from the same position, even using a different transient waypoint ID. Never
claim STOP merely because motion is stuck. Geometry guards remain mandatory.
The controller stops a phase if the loop persists after recovery. Do not
request repeated turns just to accumulate more semantic votes; changing
hazard labels is not new measured geometry. Inspect an unresolved obstacle
from a genuinely different safe location if offered, otherwise report
unresolved. In-place inspection has a hard budget even if new pixels appear.

GEOMETRY CORRECTION AUTHORITY (all mapping phases):
If an apparently open real passage is blocked on the map, you may inspect
existing offered views or navigate to a safe alternative viewpoint, then
DIRECTLY edit the false obstacle. geometry_repair_candidates lists exact
editable hypotheses R... on the map (orange). The additional review image
shows the original evidence reference, outlined glass polygon or actual
depth-supported floor pixels. Compare imagery, map and failure feedback.
When a review_water_region is offered, inspect the outlined original views together.
Use the same standalone geometry_repair action with an additional verdict:
"confirmed" for a real pool/water surface, "false_positive" only when the shown
outline clearly covers dry floor/carpet or another non-water object, "uncertain"
when there is not enough visual evidence. This never creates free geometry.
Review the region before trying to cross it; do not re-review an unchanged
confirmed/uncertain footprint. Cite every offered evidence reference.
When the evidence shows an erroneous glass projection or a contradicted
RGB-D wall, use this standalone action:
{"geometry_repair":{"target_id":"<offered R id>","evidence_refs":["<shown frame:view>"],"reason":"explain exactly why the wall is false"}}
Do NOT combine it with movement, hazard marks or STOP. Do not use it for a
real wall, closed door, glass barrier, drop, pool, black missing-ground
region, unseen space, or just because a route is inconvenient. You are
authorised to withdraw a specific erroneous obstacle hypothesis; the
controller preserves raw measurements and recomputes supported ground,
clearance and connectivity, not an invented green free-space polygon.
After correction read actual repair feedback and choose a newly offered
route if available. Do not repeatedly turn to inspect a contradiction
already clear in the provided evidence. Every edit and outcome is logged.
If geometry_repair_only_on_final_recovery is true, this is the last repair
opportunity before a loop stop. Return an offered geometry_repair or end
with the appropriate blocked result. Do not request a further turn or move.

GPT-DIRECTED EXPLORATION (local and global):
You decide WHERE to explore and WHAT to inspect. The controller computes connected
candidate poses and executes safe routes; it does not choose your mapping destination
in gpt_directed mode. Review the map and current images at each new decision.
Choose navigate_to for an offered connected waypoint, preferably a useful frontier
approach rather than incremental commands along a known route. After arrival or a
failed route, examine last_action_feedback and the fresh RGB-D/range observation.
You may explicitly look left/right/back with {"yaw":30,"steps":0} (positive yaw
turns left, negative right), using only the offered scan_yaws. This rotates the actual
robot and captures new observations, even if survey_available is false. Choose an
untried useful angle or a different safe viewpoint, not repeated turns. A look never
authorizes translation. After that look, you receive a new observation and can pick
another angle, guarded forward step, or destination. Prefer navigation to a new
informative position over repetitive scans; last_action_new_evidence_cells and the
frontier history help identify low-gain travel. No arbitrary coordinates or unsafe
moves; the controller validates every choice. A program-reported no sampled gap is
not proof that a room or the whole map is complete.
GLOBAL FRONTIER WORKFLOW:
1. Choose one stable frontier ID. Prefer uninspected/high-information supported openings, stairs,
   and nearby informative boundaries over repeated inspection of the same wall.
   F1/F2 are present-image labels only; the ID, floor_id and history persist.
   An elevation_passage is a programme-detected suspected staircase/ramp, based on
   one or more measured height-changing steps. elevation_evidence_kind distinguishes
   multi_tread from isolated_local_step. An isolated step is not proof of a second
   floor; prioritize real openings and multi-tread evidence, and do not pursue small
   isolated hypotheses repeatedly unless they lead to new supported space. Navigate to its offered approach and
   use only live supported elevation actions in the correct up/down direction.
   A visible upper landing is not a verified connection; a 0.48m height layer is
   not a storey. The multilevel audit distinguishes connected floor-like levels,
   pending elevation entrances and per-layer boundaries. No evidence of further
   levels does not prove a building has only one storey.
2. Use navigation_targets and known_frontier_routes: choose navigate_to:<the
   offered target_id> for the frontier approach. The controller navigates directly
   through measured connected space without calling GPT at each intermediate step.
   It returns at the approach, on a genuine safety blockage, or at its action
   budget. Do not steer directly toward a distant center through walls or floors.
3. At the known approach, inspect actual RGB and the available survey/scan directions.
   Associate each inspection or exploratory yaw/steps with frontier_id. Prefer a
   genuinely different viewpoint when recent_attempts show the same pose/direction
   failed. A collision or depth_guard means that particular approach is unsafe,
   not that the unexplored region is a wall. Reassess and try another supported
   approach or select a different unresolved target; do not endlessly retry.
4. Distinguish observed portals/staircases, occluded interior gaps, solid physical
   barriers, and sensor dropout in reason using short factual language. An enclosed
   subwidth unknown cell is not a navigable doorway, but remains unknown evidence.
   A contradictory_passage is a measured floor/obstacle conflict near another
   observed component: inspect from a different offered safe approach, or use
   geometry_repair if the offered evidence shows a false obstacle. Never
   declare it free or try to cross an occupied seam. Small height variations
   on already connected ground are not a new staircase or mapping objective.
   GPT cannot delete, close, relabel or certify a frontier. If a remote layer has
   no known route, do not assume connection or teleport; investigate a genuine
   intervening opening. Disconnected visited locations remain a global blocker.
5. If all safe candidate actions are exhausted without resolving gaps, report
   blocked:true with specific frontier IDs, layer and evidence limitations; never
   mark a map complete merely to meet an action or call budget. Prefer untried
   productive boundaries to repeated visits to the same sensor dropout.
Unblocked end:true is permitted only when global_geometry_ready is true AND you
find no further unresolved reachable or visually indicated area. If evidence remains
incomplete but you cannot safely progress, output end:true, blocked:true and a specific
reason. The controller may export the verified connected portion as a partial map;
this is NOT complete coverage. Do not ask for repeated scans of missing surfaces.
Never claim full coverage without evidence. The global sweep has a separate
finite action cap, and no minimum number of actions; all task metrics stop at task_end_step.
Unknown is neither a wall nor confirmed free. Never invent geometry or connect across walls.
No teleportation or official pathfinder queries. Use safe listed yaw/step or scan_yaws
options, and controller-valid survey:true. Optional deferred_frontiers and semantic cues
must refer to the supplied current evidence. Output one JSON object: yaw, steps, room, optional room_features,
cues, reason, uncertainty, optional survey_cues/deferred_frontiers/local_intent;
or navigate_to:<offered target ID> (all phases, no manually supplied yaw/steps);
or geometry_repair:<offered repair with evidence references and reason>;
or survey:true; or stop:true (TASK), explore_after_stop:true/false;
or end:true (unresolved TASK / finish LOCAL / finish GLOBAL), with blocked:true and a
reason if GLOBAL is incomplete. Optional frontier_id associates an actual survey, scan
or movement with a supplied unresolved boundary. Keep room and object semantics atomic:
"stairs", "landing", "corridor", "room" are types, not directional descriptions."""

REVIEW_PROMPT = """You are an evidence-grounded semantic reviewer of a reusable indoor map.
""" + SEMANTIC_MAP_ANNOTATION_GUIDE + """
Geometry, topology, region partitions, detector instances and reachable approaches have already
been calculated by programs. Never redraw occupancy, change positions, or infer connections.
Use the complete sensor map/audit and selected representative real images with their view IDs.
Height-layer panels are separate slices of the actual acquired 3-D evidence.
A partial coverage audit is an intentionally exportable connected map, not an
assertion that missing surfaces are walls. Black RGB with missing depth is
unobserved: do not annotate the black patch or request a physical revisit just
to fill such a sensor dropout. Use other supplied views for semantic details;
request revisits only for concrete, observed physical inconsistencies affecting
the verified map. Leave unsupported objects and relations unconfirmed.
Dark cells are blocked, including directly observed or corroborated ground-support boundaries (not necessarily physical walls);
only green geometry is confirmed traversable. Gray is not confirmed traversable.
Do not label blocked or unknown cells as walkable regions or object approach points. Do not
merge regions merely because they overlap in XZ or share a category. Label recognizable
stairs and landings individually; physical cross-layer links and paired lower/upper
anchors are program-derived from continuous executed motion. Preserve the pairs.
Do not infer a staircase instead of a ramp unless visible evidence supports it.
Return structured semantic facts in the supplied schema. If input.region_partition_locked
is true, the globally verified region tree is already complete: return an EMPTY
region_updates object and review only object instances, relations and geometry revisits.
Do not re-label, merge or subdivide its regions. Otherwise, review EVERY region with a
supplied view, even if its provisional label seems correct. Use a short conventional room category
based on actual visual evidence (e.g. theater room, bathroom, living room). Never use the
navigation instruction or official labels as evidence. If its purpose cannot be identified,
use category "room", "area" or "space", status "uncertain", with one to three actually observed interior object
or visual-feature noun phrases (e.g. ["sofa","television"], ["red wallpaper"]).
The program sets the display name equal to category, never appends features; do not output label or description. No position words,
neighboring-room references or entrance directions in names/features. Do not guess function.
For known types, omit redundant features; only add features that distinguish similar regions.
OBJECT ANNOTATION AND VERIFICATION:
Treat detector output as proposals, not confirmed world facts. Inspect the given image
and detection box. For each reviewed proposal, use confirmed only when its category
and individual identity are visually supported; corrected when another concise object
category is more accurate; uncertain when evidence is insufficient; rejected when it is
not a real distinct object, is a duplicate of an already recorded physical instance,
or belongs to structure/region/surface information instead of the object layer.
If two proposals refer to the same physical object, keep the best supported instance
and reject the redundant proposal. If two objects are physically distinct, retain both
even if they have the same category. Do not reject solely because an object is small.
When detector_owned_objects is true in the review input, SAM 3.1 owns
object instances and category labels: new_entities must be empty, do not use
corrected status or change categories. Do not add subtype aliases: language aliases
are handled by the fixed vocabulary. Confirm, mark uncertain or reject false or
duplicate existing detections; retain factual attributes and navigation_role.
In other modes, use new_entities only for a genuinely missed independent object seen in
the supplied images; place exact normalized image pins ON the object. Do not add a second instance
just because a new image, synonym or color describes the same one. Do not add structural
or surface entities or their approach pins. Use short categories; aliases only for
genuine synonyms; attributes only for observed distinctions that matter. For example:
two separate sofas both have category "sofa", one may have attributes {"shape":"curved"}
and the other {"shape":"straight"} if actual views support that difference.
Avoid descriptions and an exhaustive list of colors/materials. All facts must be grounded
in the same object's visual evidence and must remain useful across future instructions.
NAVIGATION HIERARCHY: We want a sparse high-level map for selecting a region or route,
and detailed local evidence for final positioning only when the robot is nearby.
For each verified or new object assign navigation_role:
- global_landmark: a stable, visually distinctive object that genuinely helps choose a
  region, route, or recognize a major place. Select a sparse subset across the map.
  A bed, sofa or dining table may qualify when it has this spatial role, but these
  are examples, not a category whitelist. Do not promote every large or repeated object.
- local_object: all other useful objects, especially small accessories, ordinary repeated
  items or objects of uncertain spatial importance. Retain them and their approach
  positions; the robot will use them only within local reachable distance.
  Unconfirmed or uncertain identities must not be global landmarks.
Important functional regions receive their own high-level representatives automatically.
One global landmark gets at most one representative high-level approach; other approaches
remain available locally. Do not promote a small object just because it might be a task
goal. Judge its role from the environment and future navigation utility, not a specific task.
For existing objects, cite their supplied evidence. For navigation-critical objects, optionally
provide approach_pins: up to six visibly free FLOOR pixels with precise object-relative
kinds (front, behind, left_side, right_side, foot_of_bed, head_of_bed, inside, outside). Use only if the side or position is distinguishable in the SAME evidence view;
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
    if request.get("geometry_repair_only_on_final_recovery") and not (
            "geometry_repair" in choice or choice.get("end")):
        raise ValueError("last loop recovery allows only an evidence-bound repair or unresolved END")
    if "geometry_repair" in choice:
        from .geometry_repair import validate_choice
        return validate_choice(choice,request)
    scope=request.get("exploration_scope")
    if "frontier_id" in choice:
        if not isinstance(choice["frontier_id"],str) or choice["frontier_id"] not in {
                row["id"] for row in request.get("frontier_catalog",[])}:
            raise ValueError("frontier_id must name a currently offered boundary")
    if choice.get("follow_frontier_route"):
        if any(k in choice for k in ("yaw","steps","navigate_to")) or any(choice.get(k) for k in ("stop","end","survey")):
            raise ValueError("follow_frontier_route is a separate route action")
        route=next((r for r in request.get("known_frontier_routes",[])
                    if r["id"]==choice.get("frontier_id")),None)
        if route and route.get("target_id"):
            choice={**choice,"navigate_to":route["target_id"]}
        else:
            # Legacy requests without a waypoint catalogue retain the old schema.
            if "navigation_targets" in request or request["phase"]!="POST_TASK" or scope!="global_completion" or not route or not route.get("next_action"):
                raise ValueError("no safe known-path destination for this frontier; inspect or choose another")
            choice={**choice,**route["next_action"]}
    if "navigate_to" in choice:
        if any(k in choice for k in ("yaw","steps","target_position","position","floor_id")) or any(choice.get(k) for k in ("stop","end","survey")):
            raise ValueError("navigate_to is a separate destination action; supply only an offered ID")
        if request.get("action_budget_exhausted") or not isinstance(choice["navigate_to"],str):
            raise ValueError("destination action unavailable")
        target=next((t for t in request.get("navigation_targets",[]) if t["id"]==choice["navigate_to"]),None)
        if target is None:
            raise ValueError("navigate_to must name an offered connected destination")
        if target.get("frontier_id"):
            if choice.get("frontier_id",target["frontier_id"])!=target["frontier_id"]:
                raise ValueError("frontier_id disagrees with selected destination")
            choice={**choice,"frontier_id":target["frontier_id"]}
        elif "frontier_id" in choice:
            raise ValueError("ordinary waypoint cannot claim a frontier approach")
        if scope=="local_region" and request["phase"]=="POST_TASK" and target.get("frontier_id") in {
                row["id"] for row in (choice.get("deferred_frontiers") if isinstance(choice.get("deferred_frontiers"),list) else []) if isinstance(row,dict) and "id" in row}:
            raise ValueError("cannot travel to a frontier deferred in the same local decision")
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
                      and request.get("post_task_available") and not request.get("local_review_required")
                      or request["phase"]=="POST_TASK" and choice.get("end"))
        if pending and ending_local and not choice.get("local_blocked"):
            raise ValueError("local gaps remain: continue, defer a visibly onward boundary, or report a specific blockage")
        if (choice.get("stop") and choice.get("explore_after_stop") and "route_station_check" in request
                and not request.get("local_review_required") and not pending and not request.get("post_task_possible_survey_yaws") and not request.get("revisit_requests")
                and not any(x.get("unvisited") for x in request.get("observed_elevation_steps",{}).values())):
            raise ValueError("no remaining local evidence gap: finish without redundant free exploration")
    if (request["phase"]=="POST_TASK" and scope=="local_region" and not any(choice.get(k) for k in ("stop","end","survey"))
            and (choice.get("steps",0)>0 or choice.get("navigate_to")) and choice.get("local_intent") not in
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
    elif not choice.get("end") and not choice.get("navigate_to"):
        yaw,count=choice.get("yaw"),choice.get("steps")
        if request.get("action_budget_exhausted") or type(yaw)!=int or type(count)!=int or not ((count==0 and yaw in request.get("scan_yaws",[])) or 1<=count<=request["max_forward_steps_by_yaw"].get(f"{yaw:+d}",0)):
            raise ValueError("invalid or unsafe mapping action")
    from ..semantic.semantic_atoms import atom, region_fields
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


def is_mapping_supplement(context):
    if context.get("phase") == "POST_TASK":
        return True
    return context.get("phase") == "TASK" and any(
        context.get(key) for key in ("mapping_supplement", "route_survey",
                                     "mapping_loop_recovery", "geometry_repair_only_on_final_recovery"))


def mapping_decision(teacher, request, images, *, supplement_enabled):
    response = teacher.json_request(MAPPING_PROMPT, request, images)
    if (supplement_enabled and request.get("phase") == "TASK" and not is_mapping_supplement(request)
            and isinstance(response, dict) and (response.get("geometry_repair") or response.get("survey"))):
        # A task decision can identify the need to map a gap. Let the supplement
        # model review the evidence before a mapping action is executed.
        prompt = MAPPING_PROMPT + (
            "\nThis is a supplementary review during an active instruction. Decide whether "
            "the evidence supports a necessary survey or geometry repair. Otherwise choose "
            "the best permitted action for the instruction."
        )
        return teacher.json_request(prompt, {**request, "mapping_supplement": True}, images)
    return response


class MappingTeacher(Teacher):
    def request_settings(self, context):
        settings = self.cfg.get("mapping_supplement") if is_mapping_supplement(context) else None
        if settings and settings.get("model"):
            return {"model": settings["model"], "reasoning_effort": settings.get("reasoning_effort", "medium")}
        effort = self.cfg.get("reasoning_effort")
        if self.inbox:
            return {"model": self.configured_model,
                    "reasoning_effort": effort or self.cfg.get("codex_reasoning_effort", "medium")}
        return {"model": self.model, **({"reasoning_effort": effort} if effort else {})}

    def interactive_response(self, call, request_hash, system, context, images):
        directory = Path(self.inbox).resolve() / request_hash
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "request.json", {
            "call": call, "stage": str(self.root), "system": system, "context": context,
            "images": [str(Path(path).resolve()) for path in images],
            "usage_path": str(directory / "usage.json"),
            "codex_reviewer": self.request_settings(context),
        })
        print(f"Waiting for Codex response in {directory}", flush=True)
        response = directory / "response.json"
        started = perf_counter()
        deadline = started + self.cfg.get("interactive_timeout_s", 7200)
        status_path = self.root / "teacher_status.json"
        status = {"call":call, "request":str(directory / "request.json"),
                  "response":str(response), "phase":context.get("phase","review")}

        def update(state, detail=None):
            row = {**status, "state":state, "detail":detail, "elapsed_s":round(perf_counter()-started,2)}
            if self.cfg.get("landmark_workers", 1) > 1:
                write_json(directory / "status.json", row)
            write_json(status_path, row)

        update("waiting_for_gpt")
        heartbeat = started + 60
        rejected = None
        last_error = None
        while True:
            try:
                stat = response.stat()
                fingerprint = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if fingerprint != rejected:
                    result = read_json(response)
                    if not isinstance(result,dict):
                        raise ValueError("response must be a JSON object")
                    update("response_received")
                    return result
            except FileNotFoundError:
                pass
            except ValueError as error:
                rejected = fingerprint
                last_error = str(error)
                update("invalid_response",last_error)
                print(f"Invalid JSON in {response}; replace the response to continue",flush=True)
            now = perf_counter()
            if now >= deadline:
                update("timed_out")
                raise TeacherError(f"interactive response timed out: {directory}")
            if now >= heartbeat:
                update("invalid_response" if rejected is not None else "waiting_for_gpt",last_error)
                print(f"Still waiting for GPT ({round(now-started)} s): {response}",flush=True)
                heartbeat = now + 60
            sleep(min(.25,deadline-now))

    def request_hash(self, system, context, images):
        # Keep unchanged API settings compatible with existing cache entries.
        # Codex answers and supplemental requests include their effective model and effort.
        return digest({"protocol":"mapping_teacher_v2","system":system,"context":context,
                       **self.request_settings(context),"images":[file_digest(p) for p in images],
                       **({"image_detail":self.cfg["image_detail"]} if self.cfg.get("image_detail") else {}),
                       **({"review_cache_protocol":"validated_v2","endpoint":self.base,
                           "output_limit":self.cfg["max_output_tokens"]}
                          if self.cfg.get("shared_cache_dir") else {})})

    def accept_review(self, system, context, images, response):
        """Publish only caller-validated offline review results atomically."""
        if self.cfg.get("shared_cache_dir"):
            key=self.request_hash(system,context,images)
            try:
                write_json(Path(self.cfg["shared_cache_dir"])/f"{key}.json", response)
            except OSError as error:
                self._record_review_event({"event":"shared_cache_write_failed","request":key,"error":str(error)})

    def reject_review(self, system, context, images):
        # A bad response must not be replayed from the local cache after resume.
        key=self.request_hash(system,context,images)
        (self.cache/f"{key}.json").unlink(missing_ok=True)
        if self.cfg.get("shared_cache_dir"):
            try:
                (Path(self.cfg["shared_cache_dir"])/f"{key}.json").unlink(missing_ok=True)
            except OSError:
                pass

    def _record_review_event(self, row):
        # Reservations read this same ledger, so all appends use its lock.
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            append_jsonl(self.ledger, row)
            if row["event"] == "cache_hit":
                self.cache_hits += 1
            if row["event"] in {"cache_hit", "response"}:
                record_gpt(row)

    def json_request(self, system, context, images):
        from .map_agent import active_agent
        agent=active_agent()
        if agent is not None:
            return agent.audit_request(self,system,context,images,
                                       lambda:self._json_request(system,context,images))
        return self._json_request(system,context,images)

    def _json_request(self, system, context, images):
        started=perf_counter()
        phase=context.get("phase") or self.root.name
        settings=self.request_settings(context)
        model=settings["model"]
        request_hash=self.request_hash(system,context,images)
        cache=self.cache/f"{request_hash}.json"
        candidates=[("local",cache)]
        if self.cfg.get("shared_cache_dir"):
            candidates.insert(0,("shared",Path(self.cfg["shared_cache_dir"])/f"{request_hash}.json"))
        for scope,path in candidates:
            if path.is_file():
                try:
                    result=read_json(path)
                except (OSError,ValueError):
                    continue
                hit={"event":"cache_hit","scope":scope,"request":request_hash,"model":model,
                     "phase":phase,"seconds":perf_counter()-started,"images":len(images),
                     "timestamp_utc":utc_now(),"mode":"local_cache","usage":None}
                self._record_review_event(hit)
                return result
        if self.mode=="replay":
            raise TeacherError("mapping replay miss")
        req = None
        if not self.inbox:
            content=[{"type":"text","text":json.dumps(context,ensure_ascii=False)}]
            for path in images:
                path=Path(path)
                content.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+
                                base64.b64encode(path.read_bytes()).decode(),
                                **({"detail":self.cfg["image_detail"]} if self.cfg.get("image_detail") else {})}})
            body={**settings,"max_completion_tokens":self.cfg["max_output_tokens"],
                  "response_format":{"type":"json_object"},"messages":[{"role":"system","content":system},
                    {"role":"user","content":content}]}
            req=urllib.request.Request(self.base.rstrip("/")+"/chat/completions",data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json","Authorization":f"Bearer {self.key}"})
        retries=0 if self.inbox else self.cfg.get("retries",0)
        for attempt in range(retries+1):
            call=self.reserve(request_hash,model)
            start=perf_counter()
            summary={"event":"response","id":call,"request":request_hash,"status":"failed",
                     "phase":phase,**settings,"mode":"interactive" if self.inbox else "api",
                     "images":len(images),"timestamp_utc":utc_now(),"usage":None}
            try:
                if self.inbox:
                    result=self.interactive_response(call,request_hash,system,context,images)
                    # The external Codex driver may report measured per-request usage.
                    # Never substitute estimates or whole-conversation token totals.
                    usage_path=Path(self.inbox).resolve()/request_hash/"usage.json"
                    try:
                        usage=read_json(usage_path)
                        if isinstance(usage,dict) and usage.get("call")==call and isinstance(usage.get("usage"),dict):
                            summary["usage"]=usage["usage"]
                            summary["usage_source"]="interactive_reported"
                    except (OSError,ValueError):
                        pass
                else:
                    with urllib.request.urlopen(req,timeout=self.cfg["timeout_s"]) as response:
                        raw=json.load(response)
                    summary.update(usage=raw.get("usage"),model=raw.get("model",model),
                                   usage_source="provider")
                    result=json.loads(raw["choices"][0]["message"]["content"])
                if not isinstance(result,dict):
                    raise ValueError("JSON result must be an object")
                write_json(cache,result)
                summary["status"]="ok"
                return result
            except (urllib.error.URLError,TimeoutError,ConnectionError) as error:
                status=getattr(error,"code",None)
                summary["transport_error"]=status or type(error).__name__
                transient=status is None or status in {408,429,500,502,503,504}
                if attempt==retries or not transient:
                    raise TeacherError(f"GPT request failed ({summary['transport_error']})") from error
                print(f"GPT request interrupted ({summary['transport_error']}); retrying",flush=True)
            finally:
                summary["seconds"]=perf_counter()-start
                self._record_review_event(summary)
            sleep(min(2**attempt,8))
