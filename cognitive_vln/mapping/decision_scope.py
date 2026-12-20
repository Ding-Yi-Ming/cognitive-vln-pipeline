"""One-hop model scope and canonical ownership. Native state remains complete."""
from copy import deepcopy
from dataclasses import dataclass
from math import dist
import re

@dataclass(frozen=True)
class DecisionScope:
    current_room_id: object
    current_region_id: object
    allowed_region_ids: frozenset
    room_ids: frozenset
    current_refs: frozenset
    identity_candidate_region_ids: frozenset = frozenset()
    region_index_ids: frozenset = frozenset()

def established_owner_region(state, row):
    # Only program-established bindings, never a GPT candidate region or
    # the camera's position. The final map uses the legacy 'region' field.
    if row.get("region_binding_source")=="gpt" and row.get("region_binding_status")=="established":
        return row.get("region_id")
    canonical=row.get("canonical_entity_id")
    if canonical:
        entity=state.get("entities",{}).get(canonical)
        if entity is not None:
            return established_owner_region(state, {k:v for k,v in entity.items() if k!="canonical_entity_id"})
    binding=row.get("region_binding") or {}
    method=binding.get("method")
    if row.get("status")=="rejected" or binding.get("region_is_approximate") or method=="point_observation_region_proxy":
        return None
    if method in {"physical_region_cell","position_cell","nearby_region_cell","gpt_object_region_fallback"} and not binding.get("requires_gpt_region_review"):
        return row.get("region") or row.get("region_id")
    if row.get("region_binding_status")=="established":
        return row.get("region_id")
    return None

def verified_portal_sides(row):
    # The final spatial validator publishes the measured side association
    # independently of motion verification. A blocked connection is still
    # an adjacency. Online threshold candidates alone are not side bindings.
    check=row.get("portal_consistency") or {}
    if check.get("binding_status")=="candidate" and row.get("photo_confirmation")=="confirmed":
        sides=row.get("connections",[])
    elif row.get("binding_status") in {"bound","verified","geometry_supported","verified_crossing"} or check.get("binding_status")=="verified_geometry":
        sides=row.get("connections",[])
    else:
        return frozenset()
    return frozenset(sides) if len(set(sides))==2 else frozenset()

def _position(row):
    pose=row.get("camera_pose_world") or {}
    value=pose.get("position") if isinstance(pose,dict) else pose
    return value if isinstance(value,(list,tuple)) and len(value)==3 else None

def _near_distance(points,position,*,height=0.65):
    if not isinstance(position,(list,tuple)) or len(position)!=3:return float("inf")
    try:return min((dist(p,position) for p in points if abs(p[1]-position[1])<=height),default=float("inf"))
    except (TypeError,ValueError):return float("inf")

def semantic_portal_sides(row):
    # Semantic adjacency is independent of native passage authorization.
    sides=row.get("candidate_region_ids",[])
    return frozenset(sides) if row.get("semantic_status")=="gpt_assessed" and len(set(sides))==2 else frozenset()

def build_decision_scope(state, request, *, view_priority=None):
    rooms=state.get("room_knowledge",{})
    active=state.get("active_room")
    evidence=state.get("evidence_index",{})
    current=frozenset(r for r,v in evidence.items() if request.get("frame") is not None and v.get("frame_id")==request.get("frame") and v.get("rgb_sha256"))
    region=rooms.get(active,{}).get("region_id")
    # A unique current measured camera binding supersedes stale active-room
    # memory; absence of binding does not mean all rooms are visible.
    measured={evidence[r].get("camera_region") for r in current
              if evidence[r].get("binding_status") in {"bound","no_safe_anchor"} and evidence[r].get("camera_region")}
    if len(measured)==1:
        region=next(iter(measured))
        if rooms.get(active,{}).get("region_id")!=region:
            active=next((k for k,v in sorted(rooms.items()) if v.get("region_id")==region),None)
    elif len(measured)>1:
        active=region=None
    allowed={region} if region is not None else set()
    working=state.get("working_regions",{})
    if region is not None:
        for row in state.get("portals",{}).values():
            sides=verified_portal_sides(row)
            if region in sides:allowed.update(sides)
        for row in state.get("working_portals",{}).values():
            sides=semantic_portal_sides(row)
            if region in sides:allowed.update(sides)
        # Direct GPT semantic adjacency, never recursively expand it.
        if working.get(region,{}).get("semantic_status")=="gpt_assessed":
            allowed.update(r for r in working[region].get("adjacent_region_ids",[]) if r in working)
        allowed.update(r for r,v in working.items() if v.get("semantic_status")=="gpt_assessed" and region in v.get("adjacent_region_ids",[]))
    # Re-localization candidates: actual archived inside camera positions,
    # not category similarity and not a claim of present room membership.
    points=[p for r in current if (p:=_position(evidence[r])) is not None]
    # Nearby observation stations are retrieval hints, not proof of room
    # membership. Include rooms seen from outside as well as visited rooms.
    # Even at a fresh task start retain a compact identity index independent
    # of distance; full details remain bounded and local.
    start=active is None or "TASK_START" in (request.get("cognition_event") or {}).get("reasons",[])
    eligible={rid:row for rid,row in working.items()
              if row.get("category") and row.get("semantic_status") in {"gpt_assessed","unresolved"}}
    # Known objects visible from the current cameras identify relevant regions
    # even when their historic camera stations are far away.
    region_view=view_priority.region_priorities(established_owner_region) if view_priority else {}
    ranked=[]
    for rid,row in eligible.items():
        inside=min((_near_distance(points,_position(evidence.get(ref,{}))) for ref in row.get("inside_evidence_refs",[])),default=float("inf"))
        visible=min((_near_distance(points,_position(evidence.get(ref,{}))) for ref in row.get("visible_evidence_refs",[])),default=float("inf"))
        distance=min(inside,visible+0.25)
        score=min(region_view.get(rid,4),view_priority.observation_priority(_refs(row)) if view_priority else 4)
        ranked.append((score,distance,rid))
    ranked.sort()
    identity_candidates={rid for score,distance,rid in ranked if rid not in allowed and (score<=2 or distance<=(6.0 if start else 4.0))}
    identity_candidates=set([rid for _,_,rid in ranked if rid in identity_candidates][:4])
    allowed.update(identity_candidates)
    # Small scenes receive all concise region identities; large scenes have
    # a fixed 40-row extra index, prioritized by actual local evidence.
    # No historical RGB or full room details are fetched from this index.
    index_ids={rid for rid in [r for _,_,r in ranked if r not in allowed][:40]}
    # Prefer the active identity, otherwise one deterministic canonical room
    # per region, without collapsing distinct region IDs by category.
    selected={active} if active in rooms else set()
    claimed={rooms[active].get("region_id")} if active in rooms else set()
    for ident,row in sorted(rooms.items()):
        rid=row.get("region_id")
        if rid in allowed and rid not in claimed:
            selected.add(ident);claimed.add(rid)
    return DecisionScope(active,region,frozenset(allowed),frozenset(selected),current,frozenset(identity_candidates),frozenset(index_ids))

def _refs(row):
    return set(row.get("evidence_refs",[]))|set(row.get("representative_evidence_refs",[]))|set(row.get("observation_evidence_refs",[]))

def _words(text):
    return set(re.findall(r"[^\W_]+",str(text).casefold()))-{"the","a","an","to","in","of","and","at","on","by","with","from","go","walk","turn","room","then","stop"}

def select_local_records(state,request,scope=None,*,view_priority=None):
    """Filter once, then rank and bound details. Historical pictures do not
    grant scope. Ordinary operations are not subject to memory limits."""
    scope=scope or build_decision_scope(state,request,view_priority=view_priority)
    regions=scope.allowed_region_ids
    instruction=_words(request.get("instruction",""))
    pose=request.get("pose") or {}
    position=pose.get("position") if isinstance(pose,dict) else pose
    previous=[v for v in state.get("joint_decisions",{}).values() if v.get("task")==request.get("task")]
    target_gap=(previous[-1].get("navigation") or {}).get("target_knowledge_gap") if previous else None
    evidence=state.get("evidence_index",{})
    points=[p for ref in scope.current_refs if (p:=_position(evidence.get(ref,{}))) is not None]
    gaps=state.get("knowledge_gaps",{})
    target=(gaps.get(target_gap) or {}).get("target_id")
    room_rows=state.get("room_knowledge",{})
    selected={k:{} for k in ("working_regions","working_landmarks","online_instances","entities","working_portals","working_relations","knowledge_gaps","joint_candidates")}
    audit={}
    def add(section, ident, row, reason):
        selected[section][ident]=row
        audit.setdefault(section,{})[ident]=reason
    def relevance(row,ident):
        if _refs(row)&scope.current_refs:return "current_observation"
        if ident==target:return "active_gap_target"
        words=_words(" ".join(str(row.get(k,"")) for k in ("category","proposed_category","visual_description","visual_attributes","description","reason","features")))
        if words&instruction:return "instruction_match"
        try:
            if position is not None and dist(position,row.get("position"))<=3.0:return "local_metric_distance"
        except (ValueError,TypeError):pass
        if row.get("semantic_status")=="unresolved" or row.get("region_binding_status")=="conflict":
            return "unresolved_identity"
        return None
    for ident,row in {**state.get("regions",{}),**state.get("working_regions",{})}.items():
        if ident in regions:add("working_regions",ident,row,"one_hop_region")
    for section,limit in (("working_landmarks",40),("online_instances",24),("entities",40)):
        rows=[]
        for ident,row in state.get(section,{}).items():
            owner=established_owner_region(state,row)
            now=bool(_refs(row)&scope.current_refs)
            visibility=view_priority.row_priority(row,_refs(row)) if view_priority else 4
            in_view=visibility<=2
            # Unbound candidates may be identity-matching evidence without
            # being assigned to the camera's room. Use measured local positions
            # or local historical observing stations, not global fallback.
            # Search spatially nearby identity records even if GPT previously
            # assigned a different owner. Retrieval does not change ownership.
            # Uncertain objects remain matchable, including transparent objects.
            metric=_near_distance(points,row.get("position"),height=2.0)
            station=min((_near_distance(points,_position(evidence.get(ref,{}))) for ref in _refs(row)),default=float("inf"))
            nearby=(metric<=3.0 or station<=4.0)
            if owner not in regions and not (in_view or nearby or ident==target or (owner is None and now)):
                audit.setdefault("excluded",{}).setdefault(section,{})[ident]="outside_scope_or_unbound_without_local_evidence"
                continue
            reason=("current_observation" if visibility==0 else "view_identity_candidate" if in_view else relevance(row,ident))
            if not reason and owner in regions and row.get("semantic_status") in {"gpt_assessed","unresolved"}:
                reason="local_identity_memory"
            if not reason and nearby:reason="nearby_unbound_identity"
            if not reason:
                audit.setdefault("excluded",{}).setdefault(section,{})[ident]="not_relevant"
                continue
            rows.append((ident,row,reason,min(metric,station),visibility))
        priority={"current_observation":0,"view_identity_candidate":1,"active_gap_target":0,"unresolved_identity":3,"instruction_match":4,"local_metric_distance":5,"local_identity_memory":6,"nearby_unbound_identity":6}
        ranked=sorted(rows,key=lambda x:(priority[x[2]],x[4],x[3],x[0]))
        for ident,_,_,_,_ in ranked[limit:]:audit.setdefault("excluded",{}).setdefault(section,{})[ident]="section_budget"
        for ident,row,reason,_,visibility in ranked[:limit]:
            owner=established_owner_region(state,row)
            add(section,ident,{**row,"region_id":owner,"region_binding_status":"established" if owner is not None else "pending",**({"current_view_hint":("observed","depth_compatible","in_frustum")[visibility]} if visibility<=2 else {})},reason)
    portal_details=[]
    for ident,row in {**state.get("portals",{}),**state.get("working_portals",{})}.items():
        measured=verified_portal_sides(state.get("portals",{}).get(ident,{}))
        semantic=semantic_portal_sides(row)
        local_side=bool(set(row.get("candidate_region_ids",[]))&regions) and row.get("semantic_status")=="gpt_assessed"
        current=bool(_refs(row)&scope.current_refs)
        nearby=any(_near_distance(points,_position(evidence.get(ref,{})))<=2.0 for ref in _refs(row))
        visibility=view_priority.row_priority(row,_refs(row)) if view_priority else 4
        if (scope.current_region_id is not None and scope.current_region_id in measured and measured<=regions) or current or visibility<=2 or local_side or nearby:
            actual=state.get("portals",{}).get(ident,{})
            offered_regions=regions|scope.region_index_ids
            sides=sorted(measured&offered_regions) if measured else [r for r in row.get("candidate_region_ids",[]) if r in offered_regions]
            direct=scope.current_region_id is not None and scope.current_region_id in (measured or semantic)
            portal_details.append((0 if current or direct else 1 if visibility<=2 else 2,ident,{**row,"candidate_region_ids":sides,
                **({"current_view_hint":("observed","depth_compatible","in_frustum")[visibility]} if visibility<=2 else {}),
                **({"motion_status":actual["motion"]} if "motion" in actual else {})},"direct_connection" if measured else "current_portal_candidate"))
    # Never trim directly connected/current portals; bound optional nearby
    # portal history before building the visible-ID allowlist.
    mandatory=[x for x in portal_details if x[0]==0]
    optional=sorted((x for x in portal_details if x[0]!=0),key=lambda x:(x[0],x[1]))[:max(0,30-len(mandatory))]
    for _,ident,row,reason in mandatory+optional:add("working_portals",ident,row,reason)
    known=set(regions)|set(scope.room_ids)|set().union(*(set(v) for v in selected.values()))
    useful_relations=[]
    for ident,row in state.get("working_relations",{}).items():
        if row.get("semantic_status")=="superseded":continue
        ends={row.get("subject_id"),row.get("object_id")}
        # Object ownership is already in landmark.region_id. Do not send
        # redundant object_region rows, but expose actual local spatial facts.
        lm=selected["working_landmarks"].get(row.get("subject_id"),{})
        if row.get("relation")=="object_region" and lm.get("region_id")==row.get("object_id"):continue
        if None not in ends and ends<=known:
            useful_relations.append((0 if _refs(row)&scope.current_refs else 1,ident,row))
    for _,ident,row in sorted(useful_relations,key=lambda x:(x[0],x[1]))[:24]:
        add("working_relations",ident,row,"local_relation")
    known.update(selected["working_relations"])
    globally_known=set().union(*(set(state.get(k,{})) for k in ("working_landmarks","entities","working_regions","regions","working_portals","portals","online_instances","room_knowledge")))
    for ident,row in gaps.items():
        if row.get("status") in {"resolved","rejected"}:continue
        current_room=row.get("room_id")==scope.current_room_id and scope.current_room_id is not None
        # Explicit remote room/target associations cannot be overridden by shared images.
        target_id=row.get("target_id")
        # Task-relevant gaps and gaps of offered objects/portals may be
        # resolved from another room; shared RGB alone is not scope.
        task_relevant=row.get("kind")=="task" and bool(_words(row.get("reason",""))&instruction)
        cross_target=target_id in known
        if row.get("room_id") in room_rows and row.get("room_id") not in scope.room_ids and not (task_relevant or cross_target or ident==target_gap):continue
        if target_id in globally_known and target_id not in known and not (task_relevant or ident==target_gap):continue
        in_scope=row.get("room_id") in scope.room_ids or cross_target or task_relevant or ident==target_gap or bool(_refs(row)&scope.current_refs)
        if in_scope and (ident==target_gap or cross_target or task_relevant or relevance(row,ident) or (current_room and row.get("importance")=="high")):
            add("knowledge_gaps",ident,row,"room_completion_blocker" if current_room and row.get("importance")=="high" else "local_gap")
    # Retain current high-priority gaps and the active observation target.
    # Cap the optional history; resolved gaps never enter the input.
    mandatory={k for k,v in selected["knowledge_gaps"].items() if k==target_gap or
        (v.get("room_id")==scope.current_room_id and scope.current_room_id is not None and v.get("importance")=="high")}
    optional=sorted((k for k in selected["knowledge_gaps"] if k not in mandatory),key=lambda k:(
        selected["knowledge_gaps"][k].get("importance")!="high",
        not bool(_words(selected["knowledge_gaps"][k].get("reason",""))&instruction),k))
    for ident in optional[max(0,24-len(mandatory)):]:
        selected["knowledge_gaps"].pop(ident);audit.get("knowledge_gaps",{}).pop(ident,None)
        audit.setdefault("excluded",{}).setdefault("knowledge_gaps",{})[ident]="optional_gap_budget"
    for ident,row in state.get("joint_candidates",{}).items():
        if row.get("kind")=="region_candidate" and _refs(row)&scope.current_refs:
            add("joint_candidates",ident,row,"current_region_proposal")
    return selected,audit

def rebuild_room_memberships(state, rooms=None, *, only=None):
    """Rebuild derived indexes from trusted bindings; never delete facts."""
    source_rooms=state.get("room_knowledge",{}) if rooms is None else rooms
    derived={"landmarks","entity_candidates","spatial_relations","portals","resume_task_subgoal"}
    # Do not deep-copy potentially large derived tables just to clear them.
    rooms=dict(source_rooms)
    selected=set(rooms) if only is None else set(only)&rooms.keys()
    if not selected:return rooms
    canonical={}
    active=state.get("active_room")
    for ident,row in sorted(source_rooms.items(),key=lambda x:(x[0]!=active,x[0])):
        if row.get("region_id") is not None:canonical.setdefault(row["region_id"],ident)
        if ident not in selected:continue
        rooms[ident]=row=deepcopy({k:v for k,v in row.items() if k not in derived})
        for key in ("landmarks","entity_candidates","spatial_relations","portals"):row[key]={}
    for source,dest in (("working_landmarks","landmarks"),("entities","entity_candidates"),("online_instances","entity_candidates")):
        for ident,row in state.get(source,{}).items():
            owner=established_owner_region(state,row)
            rid=canonical.get(owner)
            if rid in selected:rooms[rid][dest][ident]={**deepcopy(row),"region_id":owner}
    for ident,row in {**state.get("working_portals",{}),**state.get("portals",{})}.items():
        sides=verified_portal_sides(row) or semantic_portal_sides(row)
        for side in sides:
            if canonical.get(side) in selected:rooms[canonical[side]]["portals"][ident]=deepcopy(state.get("working_portals",{}).get(ident,row))
    for rid in selected:
        room=rooms[rid]
        owned=set(room["landmarks"])|set(room["entity_candidates"])|set(room["portals"])
        if room.get("region_id"):owned.add(room["region_id"])
        for ident,row in state.get("working_relations",{}).items():
            if row.get("semantic_status")!="superseded" and {row.get("subject_id"),row.get("object_id")}<=owned:
                room["spatial_relations"][ident]=deepcopy(row)
    return rooms

def refresh_semantic_room_memberships(previous,current,rooms=None):
    """Exactly rebuild affected room indexes, retaining unaffected room rows.

    Ownership corrections affect both rooms. Region alias/canonical changes,
    portal sides, relation edits and native entity binding changes are included.
    Full table comparison is retained for correctness; no unrelated room's
    member payloads or relation indexes are reconstructed.
    """
    old_rooms=previous.get("room_knowledge",{})
    source=current.get("room_knowledge",{}) if rooms is None else rooms
    fields=("landmarks","entity_candidates","spatial_relations","portals")
    def canonical(state,rows):
        out={}
        for rid,row in sorted(rows.items(),key=lambda x:(x[0]!=state.get("active_room"),x[0])):
            if row.get("region_id") is not None:out.setdefault(row["region_id"],rid)
        return out
    before=canonical(previous,old_rooms);after=canonical(current,source)
    dirty={rid for rid,row in source.items() if rid not in old_rooms
           or row.get("region_id")!=old_rooms[rid].get("region_id")
           or any(field not in row for field in fields) or "resume_task_subgoal" in row}
    for region in before.keys()|after.keys():
        if before.get(region)!=after.get(region):dirty.update((before.get(region),after.get(region)))
    for section in ("working_landmarks","entities","online_instances"):
        old=previous.get(section,{});new=current.get(section,{})
        for ident in old.keys()|new.keys():
            a=old.get(ident);b=new.get(ident)
            ar=before.get(established_owner_region(previous,a)) if a is not None else None
            br=after.get(established_owner_region(current,b)) if b is not None else None
            if ar!=br or a!=b:dirty.update((ar,br))
    old_portals={**previous.get("working_portals",{}),**previous.get("portals",{})}
    new_portals={**current.get("working_portals",{}),**current.get("portals",{})}
    for ident in old_portals.keys()|new_portals.keys():
        a=old_portals.get(ident,{});b=new_portals.get(ident,{})
        ar={before.get(side) for side in (verified_portal_sides(a) or semantic_portal_sides(a))}
        br={after.get(side) for side in (verified_portal_sides(b) or semantic_portal_sides(b))}
        if ar!=br or a!=b or previous.get("working_portals",{}).get(ident)!=current.get("working_portals",{}).get(ident):
            dirty.update(ar|br)
    old_rel=previous.get("working_relations",{});new_rel=current.get("working_relations",{})
    changed=[(ident,old_rel.get(ident),new_rel.get(ident)) for ident in old_rel.keys()|new_rel.keys()
             if old_rel.get(ident)!=new_rel.get(ident)]
    if changed:
        for rid,room in source.items():
            if rid in dirty:continue
            owned=set(room.get("landmarks",{}))|set(room.get("entity_candidates",{}))|set(room.get("portals",{}))
            if room.get("region_id"):owned.add(room["region_id"])
            if any(ident in room.get("spatial_relations",{}) or any(
                    row and {row.get("subject_id"),row.get("object_id")}<=owned for row in (a,b))
                    for ident,a,b in changed):dirty.add(rid)
    dirty.discard(None)
    return rebuild_room_memberships(current,source,only=dirty)

def refresh_detection_room_memberships(state,landmarks,changed):
    """SAM changes detection evidence, not ownership or relation endpoints.
    Copy only touched room/member tables; fall back on ownership mismatch.
    """
    rooms=state.get("room_knowledge",{})
    canonical={}
    for rid,row in sorted(rooms.items(),key=lambda x:(x[0]!=state.get("active_room"),x[0])):
        if row.get("region_id") is not None:canonical.setdefault(row["region_id"],rid)
    out=dict(rooms);touched=set()
    for lid in changed:
        old=state.get("working_landmarks",{}).get(lid,{})
        row=landmarks[lid]
        owner=established_owner_region(state,row)
        rid=canonical.get(owner)
        if owner!=established_owner_region(state,old):
            return rebuild_room_memberships({**state,"working_landmarks":landmarks})
        if rid is None:continue
        if lid not in rooms[rid].get("landmarks",{}):
            return rebuild_room_memberships({**state,"working_landmarks":landmarks})
        if rid not in touched:
            out[rid]={**rooms[rid],"landmarks":dict(rooms[rid]["landmarks"])}
            out[rid].pop("resume_task_subgoal",None)
            touched.add(rid)
        out[rid]["landmarks"][lid]={**deepcopy(row),"region_id":owner}
    return out

def validate_visible_decision(joint, context):
    """Additional model-view allowlist, before binding new IDs or native validation."""
    semantic=context.get("known_semantic_ids",{})
    regions=set(context.get("working_regions",{}))|set(context.get("region_identity_index",{}))
    entities=set(semantic.get("entities",[]))|set(semantic.get("online_instances",[]))
    landmarks=set(context.get("working_landmarks",{}))
    portals=set(context.get("working_portals",{}))
    gaps=set(context.get("open_knowledge_gaps",{}))
    rc=context.get("room_context") or {}
    rooms=set(rc.get("rooms",{}))
    relations=set(context.get("working_relations",{}))
    all_ids=regions|entities|landmarks|portals|gaps|rooms|relations|set(semantic.get("joint_candidates",[]))
    def check(values,allowed):
        if any(x is not None and x not in allowed for x in values):
            raise ValueError("semantic ID was not offered in this model request")
    for stroke in [*joint.boundary_edits,*joint.map_boundary_edits]:
        sides=getattr(stroke,"sides",[])
        check(sides,regions)
        if len(set(sides))!=len(sides):
            raise ValueError("use distinct region IDs for boundary sides")
    for row in ([joint.scene_understanding] if joint.scene_understanding else [])+joint.region_updates:
        check([row.region_id,*row.adjacent_region_ids],regions)
    d=joint.room_exploration
    for row in [*joint.landmark_discovery,*(d.important_landmarks if d else [])]:
        check([row.landmark_id],landmarks);check([row.region_id],regions);check([row.matched_entity_id,*row.candidate_entity_ids],entities)
    for row in joint.entity_associations:check(row.candidate_entity_ids,entities)
    for row in joint.portal_proposals:check([row.portal_id],portals);check(row.candidate_region_ids,regions)
    for row in joint.spatial_relations:check([row.subject_id,row.object_id],all_ids)
    # Geometry conflict IDs are valid only as audit-only review requests;
    # they never enter semantic identity matching or authorize a repair.
    geometry={x.get("id") for x in context.get("geometry_repair_candidates",[]) if isinstance(x,dict)}
    for row in joint.map_updates:
        check([row.target_id],all_ids|geometry if row.operation=="request_review" else all_ids)
    for row in joint.identity_merges:
        allowed={"region":regions,"landmark":landmarks,"portal":portals}[row.kind]
        check([row.keep_id,row.merge_id],allowed)
    for row in [*joint.perception_requests,*(d.perception_requests if d else [])]:
        check(row.target_entity_ids,entities);check(row.target_region_ids,regions);check(row.target_portal_ids,portals)
    check([joint.navigation.target_knowledge_gap],gaps)
    if d:
        check([d.room_id],rooms|{rc.get("room_candidate_id")})
        check(d.important_entities,entities);check(d.important_relations,relations);check(d.portal_assessments,portals)
        check([x.gap_id for x in d.unresolved_knowledge],gaps)
        check(d.resolved_knowledge_refs,all_ids|set(context.get("joint_evidence_refs",[])))
