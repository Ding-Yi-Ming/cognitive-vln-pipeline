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
        # These tests script only motion; a mandatory room assessment still
        # needs current offered measured evidence. Never claim room sufficiency
        # or invent semantic facts on the synthetic camera images.
        if request.get("room_assessment_required"):
            context=request["room_context"]
            refs=context["room_candidate_evidence"]
            assert refs, "mandatory room assessment has no current measured evidence"
            dimension={"status":"uncertain","reason":"synthetic motion fixture has no room labels",
                       "observed_facts":[],"unresolved_areas":["room contents and extent"],"evidence_refs":refs[:1]}
            result["room_exploration"]={
                "room_id":context.get("active_room_id") or context["room_candidate_id"],
                "room_understanding":"room identity not established by this synthetic motion fixture",
                "object_visibility_assessment":dict(dimension),
                "traversable_space_assessment":dict(dimension),
                "exploration_status":"continue","sufficiency_reason":"insufficient semantic evidence",
                "evidence_refs":refs[:1]}
        return result
