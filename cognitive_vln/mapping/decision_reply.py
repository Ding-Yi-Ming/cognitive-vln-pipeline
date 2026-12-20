"""Validate one model turn, including explicit corrections to an uncommitted reply."""
from copy import deepcopy

from pydantic import ValidationError

from .decision_scope import validate_visible_decision
from .map_agent_models import AgentAction, JointMappingDecision, MappingReply
from .map_agent_tools import validate_joint
from .map_point import bind_point
from .model_context import operation_keys, restore_response_aliases
from .room_exploration import bind_new_gap, bind_room_identity
from .semantic_cuts import edit_partition


def validation_feedback(error):
    if not isinstance(error, ValidationError):
        return str(error)[:1000]
    messages = []
    for issue in error.errors(include_url=False, include_context=False, include_input=False):
        loc = list(issue["loc"])
        # Pydantic includes the discriminator value in a union error path.
        if loc[:1] in (["boundary_edits"], ["map_boundary_edits"]) and len(loc) > 2 and loc[2] in {"add", "update", "confirm", "remove"}:
            loc.pop(2)
        path = ".".join(map(str, loc)) or "reply"
        hint = issue["msg"]
        if path == "room_exploration.room_id":
            hint = "omit room_id, select the region in scene_understanding"
        messages.append(f"{path}: {hint}")
    return "\n".join(messages)[:1500]


def correction_context(context, previous, feedback):
    """The rejected reply stays in the same model-visible alias namespace."""
    result = dict(context, validation_feedback=feedback)
    if isinstance(previous, dict):
        schema = deepcopy(context["action_schema"])
        required = schema.pop("required", [])
        # An invalid action cannot be fixed by dropping unrelated proposals.
        # Leave navigation optional for errors elsewhere in the joint reply.
        try:
            AgentAction.model_validate(previous.get("navigation"))
        except ValidationError:
            schema["required"] = ["navigation"]
        removable = sorted(set(previous) - set(required))
        if removable:
            schema["properties"]["omit_fields"] = {
                "type": "array", "items": {"type": "string", "enum": removable}, "uniqueItems": True,
            }
        schema["minProperties"] = 1
        result.update(previous_invalid_response=previous, action_schema=schema)
    return result


def apply_correction(previous, patch):
    """Replace only fields the model specifies. Validate the entire result next."""
    if not isinstance(patch, dict) or not patch:
        raise ValueError("return the corrected top-level fields in a JSON object")
    omitted = patch.get("omit_fields", [])
    if (not isinstance(omitted, list) or any(not isinstance(k, str) or k not in previous
            or k == "navigation" or k in patch for k in omitted) or len(set(omitted)) != len(omitted)):
        raise ValueError("omit_fields must name distinct previous optional fields without replacements")
    return {**{k: v for k, v in previous.items() if k not in omitted},
            **{k: v for k, v in patch.items() if k != "omit_fields"}}


def validate_reply(raw, aliases, visible, request, state, phase, evidence_root, resolve_point=None, map_floor=None):
    reply = MappingReply.model_validate(raw)
    if (reply.navigation.operation, reply.navigation.target_id) not in operation_keys(visible):
        raise ValueError("navigation.operation and navigation.target_id must match one operation_catalog entry")
    native = restore_response_aliases(reply.model_dump(exclude_unset=True), aliases)
    joint = JointMappingDecision.model_validate(native)
    validate_visible_decision(joint, visible)
    joint = bind_room_identity(joint, request, state)
    joint = bind_new_gap(joint, state, request)
    bound = bind_point(request, joint.navigation.map_point, resolve_point)
    validate_joint(joint, bound, state, phase)
    room = joint.room_exploration
    if room:
        def unique(items):
            return list({x.model_dump_json(): x for x in items}.values())
        joint = joint.model_copy(update={
            "landmark_discovery": unique([*joint.landmark_discovery, *room.important_landmarks]),
            "perception_requests": unique([*joint.perception_requests, *room.perception_requests]),
        })
    inspection_ids = {r["id"] for r in visible.get("observation_candidates", [])}
    if joint.navigation.target_id in inspection_ids and not joint.observation_request:
        raise ValueError("observation_request must describe the expected knowledge for this task detour")
    targets = {target for _,target in operation_keys(visible)}
    if any(x.requested_viewpoint is not None and x.requested_viewpoint not in targets
           for x in joint.landmark_discovery):
        raise ValueError("landmark_discovery.requested_viewpoint must name an offered viewpoint")
    cuts = edit_partition(joint.boundary_edits, joint.map_boundary_edits, state, request, evidence_root, map_floor)
    from ..semantic.online_spatial_plan import bind_areas
    return joint, cuts, bind_areas(joint,state,request,map_floor,cuts)
