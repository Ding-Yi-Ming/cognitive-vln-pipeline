"""Generate permitted operation IDs and translate validated operations into native tools.

The mapping executor still enforces its original swept-footprint, hazard, route,
loop and action-budget validators. This module accepts no model motion fields.
"""
from .map_agent_models import AgentAction, MapAgentPhase

def operation_catalog(request,phase):
    phase=MapAgentPhase(phase)
    task=phase==MapAgentPhase.EXPLORE_TASK
    local=phase==MapAgentPhase.LOCAL_INSPECT
    global_phase=phase==MapAgentPhase.GLOBAL_COVERAGE
    if not (task or local or global_phase):raise ValueError("not a capture operation phase")
    motion="EXECUTE_TASK_WAYPOINT" if task else "NAVIGATE_TO_VIEWPOINT"
    rows={}
    def offer(op,ident,choice,description):
        key=(op,ident)
        if key in rows:raise ValueError("duplicate offered operation")
        rows[key]={"operation":op,"target_id":ident,"choice":choice,"description":description}
    exhausted=request.get("action_budget_exhausted",False)
    repair_only=request.get("geometry_repair_only_on_final_recovery",False)
    if not exhausted and not repair_only:
        for t in request.get("navigation_targets",[]):
            offer(motion,t["id"],{"navigate_to":t["id"]},"connected waypoint or frontier approach")
        for yaw in request.get("scan_yaws",[]):
            if type(yaw) is int:
                offer("REQUEST_SURVEY",f"scan:{yaw:+d}",{"yaw":yaw,"steps":0},"guarded in-place scan")
        for yaw,maximum in request.get("max_forward_steps_by_yaw",{}).items():
            for count in range(1,int(maximum)+1):
                angle=int(yaw)
                offer(motion,f"motion:{angle:+d}:{count}",{"yaw":angle,"steps":count},"guarded local motion")
        if request.get("survey_available"):
            offer("REQUEST_SURVEY","survey",{"survey":True},"capture additional sensor directions")
    if not exhausted or repair_only:
        for row in request.get("geometry_repair_candidates",[]):
            offer("REQUEST_SURVEY","repair:"+row["id"],{"geometry_repair":{"target_id":row["id"],
                "evidence_refs":row["evidence_refs"]}},"inspect program-supplied geometry hypothesis")
    if not repair_only:
        if task:offer("STOP",None,{"stop":True},"finish current task")
        elif local:offer("COMPLETE_LOCAL_INSPECTION",None,{"end":True},"finish local inspection")
        elif request.get("global_geometry_ready"):
            offer("COMPLETE_GLOBAL_COVERAGE",None,{"end":True},"finish global coverage")
    blocked={"end":True}
    if global_phase:blocked["blocked"]=True
    elif local:blocked["local_blocked"]=True
    offer("BLOCKED",None,blocked,"report specific unresolved or unsafe condition")
    return rows

def public_catalog(catalog):
    return [{"operation":row["operation"],"target_id":row["target_id"],
             "description":row["description"]} for row in catalog.values()]

def execution_choice(action,request,phase,*,known_gaps=()):
    from copy import deepcopy
    from .teacher_mapping import validate_action
    if not isinstance(action,AgentAction):action=AgentAction.model_validate(action)
    catalog=operation_catalog(request,phase)
    offered=catalog.get((action.operation,action.target_id))
    if offered is None:raise ValueError("operation or target ID was not offered")
    if action.target_knowledge_gap is not None and action.target_knowledge_gap not in known_gaps:
        raise ValueError("unknown knowledge gap ID")
    if not action.reason.strip() or not action.purpose.strip():raise ValueError("operation needs a specific reason and purpose")
    choice=deepcopy(offered["choice"]);notes=action.observations.model_dump(exclude_defaults=True,exclude_none=True)
    inspect=notes.pop("inspect_after_stop",False);verdict=notes.pop("repair_verdict",None)
    if inspect and action.operation!="STOP":raise ValueError("only task STOP may request local inspection")
    if verdict is not None and "geometry_repair" not in choice:raise ValueError("repair verdict without offered repair")
    if "geometry_repair" in choice:
        choice["geometry_repair"]["reason"]=action.reason
        if verdict is not None:choice["geometry_repair"]["verdict"]=verdict
    if action.operation=="STOP":choice["explore_after_stop"]=inspect
    choice.update(notes,reason=action.reason)
    return validate_action(choice,request)
