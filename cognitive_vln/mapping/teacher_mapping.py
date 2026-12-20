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
        raise ValueError("executor choice must be an object")
    if "_invalid_agent_action" in choice:
        raise ValueError(choice.get("_validation_error","invalid AgentAction"))
    if any(k in choice and type(choice[k]) is not bool for k in ("stop","end","survey","explore_after_stop","blocked","partial","local_blocked","follow_frontier_route")):
        raise ValueError("phase/action flags must be JSON booleans")
    if sum(bool(choice.get(k)) for k in ("stop","end","survey"))>1:
        raise ValueError("choose just one of STOP, END or SURVEY")
    if "explore_after_stop" in choice or "local_blocked" in choice:
        raise ValueError("post-task local exploration is not a supported operation")
    from .hazards import validate_hazard_marks
    validate_hazard_marks(choice.get("hazards",[]),set(request["views"])|set((request.get("route_survey") or {}).get("frames",{})))
    if request.get("geometry_repair_only_on_final_recovery") and not (
            "geometry_repair" in choice or choice.get("end")):
        raise ValueError("last loop recovery allows only an evidence-bound repair or unresolved END")
    if "tool" in choice:
        tool=choice["tool"]
        if request.get("action_budget_exhausted") or tool not in {"REQUEST_PERCEPTION","RECALL_VIEW","UPDATE_MAP"}:
            raise ValueError("unavailable stationary operation")
        if tool=="REQUEST_PERCEPTION" and not request.get("perception_available"):
            raise ValueError("perception unavailable")
        if tool=="RECALL_VIEW" and choice.get("ref") not in request.get("memory_views",{}):
            raise ValueError("RECALL_VIEW requires an offered historical image")
        if set(choice)-{"tool","ref","reason","hazards","room","room_features","cues","survey_cues","uncertainty"}:
            raise ValueError("stationary tools cannot be combined with movement")
    if "map_point" in choice and choice.get("navigate_to")!="map_point":
        raise ValueError("map point requires its own bound destination")
    if "geometry_repair" in choice:
        from .geometry_repair import validate_choice
        return validate_choice(choice,request)
    scope=request.get("exploration_scope")
    if request["phase"]=="POST_TASK" and scope!="global_completion":
        raise ValueError("the only after-task phase is final global coverage")
    if "exploration_registry_revision" in request and choice.get("goal_revision") is not None:
        row=next((r for r in request.get("frontier_catalog",[]) if r["id"]==choice.get("frontier_id")),None)
        if row is None or row.get("goal_revision")!=choice["goal_revision"]:
            raise ValueError("observation goal revision no longer offered")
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
    if choice.get("partial") and (scope!="global_completion" or request["phase"]!="POST_TASK"
            or not choice.get("end") or choice.get("blocked") or request.get("global_geometry_ready")
            or not str(choice.get("reason") or "").strip()):
        raise ValueError("partial finish requires an incomplete global pass and a reason")
    if choice.get("blocked") and (scope!="global_completion" or request["phase"]!="POST_TASK" or not choice.get("end")):
        raise ValueError("blocked is reserved for ending an incomplete global pass")
    if request["phase"]=="POST_TASK" and scope=="global_completion" and choice.get("end"):
        if not request.get("global_geometry_ready") and not choice.get("blocked") and not choice.get("partial"):
            raise ValueError("global gaps remain; continue or explicitly report why safe progress is blocked")
        if choice.get("blocked") and (not isinstance(choice.get("reason"),str) or not choice["reason"].strip()):
            raise ValueError("blocked global pass requires a specific reason")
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
    if choice.get("stop"):
        if request["phase"]!="TASK":
            raise ValueError("STOP is reserved for the task phase")
    elif choice.get("survey"):
        if not request.get("survey_available"):
            raise ValueError("survey unavailable at this pose or action budget")
    elif not choice.get("end") and not choice.get("navigate_to") and not choice.get("tool"):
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
    from .exploration_goals import goal_binding
    return goal_binding(request,choice)


def is_mapping_supplement(context):
    if context.get("phase") == "POST_TASK":
        return True
    return context.get("phase") == "TASK" and any(
        context.get(key) for key in ("mapping_supplement", "route_survey",
                                     "mapping_loop_recovery", "geometry_repair_only_on_final_recovery"))


class MappingTeacher(Teacher):
    def request_settings(self, context):
        if self.cfg.get("interactive_provider") == "qoder":
            if not self.inbox:
                raise TeacherError("Qoder requires MAP_LLM_INTERACTIVE_DIR")
            if not self.cfg.get("model") or not self.cfg.get("reasoning_effort"):
                raise TeacherError("Qoder requires an explicit model and reasoning effort")
            # A Qoder run uses the same pinned model for navigation and supplements.
            return {"provider": "qoder", "model": self.configured_model,
                    "reasoning_effort": self.cfg["reasoning_effort"]}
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
        provider = self.cfg.get("interactive_provider", "codex")
        print(f"Waiting for {provider} response in {directory}", flush=True)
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

        waiting = "waiting_for_qoder" if provider == "qoder" else "waiting_for_gpt"
        update(waiting)
        heartbeat = started + 60
        rejected = None
        last_error = None
        while True:
            failure = directory / "reviewer_error.json"
            if failure.is_file():
                error = read_json(failure)
                if error["call"] == call:
                    update("reviewer_failed", error["detail"])
                    raise TeacherError(f"{provider} review failed: {error['detail']}")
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
                update("invalid_response" if rejected is not None else waiting,last_error)
                print(f"Still waiting for {provider} ({round(now-started)} s): {response}",flush=True)
                heartbeat = now + 60
            sleep(min(.25,deadline-now))

    def request_hash(self, system, context, images):
        from .token_ledger import deduplicate_images
        images,aliases=deduplicate_images(images)
        # Compact context and image order define the current request.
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
                from .token_ledger import record_transport
                record_transport(row)

    def json_request(self, system, context, images):
        from .map_agent import active_agent
        agent=active_agent()
        from .token_ledger import deduplicate_images
        images,aliases=deduplicate_images(images)
        if agent is not None:
            return agent.audit_request(self,system,context,images,
                                       lambda:self._json_request(system,context,images),aliases=aliases)
        return self._json_request(system,context,images)

    def _serialized_http_body(self,system,context,images):
        settings=self.request_settings(context)
        content=[{"type":"text","text":json.dumps(context,ensure_ascii=False,separators=(",",":"),allow_nan=False)}]
        for path in images:
            path=Path(path)
            content.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+
                            base64.b64encode(path.read_bytes()).decode(),
                            **({"detail":self.cfg["image_detail"]} if self.cfg.get("image_detail") else {})}})
        body={**settings,"max_completion_tokens":self.cfg["max_output_tokens"],
              "response_format":{"type":"json_object"},"messages":[{"role":"system","content":system},
                {"role":"user","content":content}]}
        return json.dumps(body).encode()

    def request_payload_size(self,system,context,images):
        # HTTP envelope uses the exact serializer used for transport. For an
        # interactive provider count the request description and attachment files;
        # the downstream provider's hidden envelope is not accessible.
        if self.inbox:
            payload={"system":system,"context":context,"images":[str(Path(p).resolve()) for p in images],
                     "settings":self.request_settings(context)}
            return len(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode())+sum(Path(p).stat().st_size for p in images)
        return len(self._serialized_http_body(system,context,images))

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
            req=urllib.request.Request(self.base.rstrip("/")+"/chat/completions",data=self._serialized_http_body(system,context,images),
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
                    # The external driver may report measured per-request usage.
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
