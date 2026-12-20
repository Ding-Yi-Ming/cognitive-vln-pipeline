"""Translate scripted test motions to the production joint-response schema.
This is only a test double; the production Agent never accepts flat actions.
Invalid test choices remain invalid so the executor's rejection is exercised.
"""
class JointTeacherFixture:
    def request_settings(self,context):
        return {"model":"test-fixture"}

    def json_request(self,system,request,images):
        choice=self.legacy_request(system,request,images)
        if not isinstance(choice,dict):return choice
        phase=request["phase"]
        motion="EXECUTE_TASK_WAYPOINT" if phase=="TASK" else "NAVIGATE_TO_VIEWPOINT"
        target=None
        if "geometry_repair" in choice:
            operation="REQUEST_SURVEY"
            target="repair:"+choice["geometry_repair"]["target_id"]
        elif choice.get("stop"):operation="STOP"
        elif choice.get("end"):operation="BLOCKED" if choice.get("blocked") or phase=="TASK" else "COMPLETE_GLOBAL_COVERAGE"
        elif choice.get("survey"):operation,target="REQUEST_SURVEY","survey"
        elif "navigate_to" in choice:operation,target=motion,choice["navigate_to"]
        elif "yaw" in choice and "steps" in choice:
            angle,count=choice["yaw"],choice["steps"]
            operation,target=("REQUEST_SURVEY",f"scan:{angle:+d}") if count==0 else (motion,f"motion:{angle:+d}:{count}")
        else:return choice
        notes={k:choice[k] for k in ("cues","survey_cues","hazards","uncertainty") if k in choice}
        if "geometry_repair" in choice and "verdict" in choice["geometry_repair"]:
            notes["repair_verdict"]=choice["geometry_repair"]["verdict"]
        result={"navigation":{"operation":operation,"target_id":target,"purpose":"scripted regression test",
                              "reason":choice.get("reason") or choice.get("geometry_repair",{}).get("reason") or "scripted regression action",
                              "observations":notes},
                "task_progress":{"possible_goal":bool(choice.get("stop"))},
                "decision_summary":"scripted regression action"}
        return result


def global_catalog(request):
    """Exercise the same binding and safety catalogue as the live controller."""
    from cognitive_vln.mapping.map_agent_models import MapAgentPhase
    from cognitive_vln.mapping.map_agent_tools import operation_catalog
    goals=[{"goal_id":f"goal:{row['id']}",**row} for row in request.get("frontier_catalog",[])]
    return operation_catalog({**request,"exploration_registry_revision":"test","frontier_catalog":goals},
                             MapAgentPhase.GLOBAL_COVERAGE)
