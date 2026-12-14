"""Formal mapping operations. Model responses never contain motion coordinates."""
from enum import Enum
from typing import Literal, Optional, Any
from pydantic import BaseModel, ConfigDict, Field

class MapAgentPhase(str,Enum):
    EXPLORE_TASK="explore_task"
    LOCAL_INSPECT="local_inspect"
    GLOBAL_COVERAGE="global_coverage"
    SPATIAL_UNDERSTANDING="spatial_understanding"
    ENTITY_REVIEW="entity_review"
    APPROACH_GENERATION="approach_generation"
    KNOWLEDGE_AUDIT="knowledge_audit"
    TARGETED_OBSERVATION="targeted_observation"
    FREEZE="freeze"
    DONE="done"
    BLOCKED="blocked"

class ObservationNotes(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    room:Optional[str]=None
    room_features:list[str]=Field(default_factory=list,max_length=3)
    cues:dict[str,list[str]]=Field(default_factory=dict)
    survey_cues:dict[str,list[str]]=Field(default_factory=dict)
    hazards:list[dict[str,Any]]=Field(default_factory=list)
    deferred_frontiers:list[dict[str,Any]]=Field(default_factory=list)
    frontier_id:Optional[str]=None
    local_intent:Optional[Literal["fill_nearby_gap","inspect_ambiguous_boundary","return_to_local_gap"]]=None
    uncertainty:Optional[str]=None
    inspect_after_stop:bool=False
    repair_verdict:Optional[Literal["confirmed","false_positive","uncertain"]]=None

class AgentAction(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    operation:Literal["EXECUTE_TASK_WAYPOINT","REQUEST_SURVEY","REQUEST_SAM_DETECTION",
        "REQUEST_ENTITY_REVIEW","REQUEST_SPATIAL_UNDERSTANDING","NAVIGATE_TO_VIEWPOINT",
        "REQUEST_PORTAL_VERIFICATION","COMPLETE_LOCAL_INSPECTION","COMPLETE_GLOBAL_COVERAGE",
        "REQUEST_FREEZE_AUDIT","STOP","BLOCKED"]
    target_id:Optional[str]=None
    purpose:str=Field(min_length=1,max_length=200)
    target_knowledge_gap:Optional[str]=None
    expected_evidence:list[str]=Field(default_factory=list,max_length=8)
    reason:str=Field(min_length=1,max_length=1000)
    observations:ObservationNotes=Field(default_factory=ObservationNotes)
