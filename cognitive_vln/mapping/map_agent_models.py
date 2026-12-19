"""Formal mapping operations. Model responses never contain motion coordinates."""
from enum import Enum
from typing import Literal, Optional, Any
from pydantic import BaseModel, ConfigDict, Field, model_validator

class MapAgentPhase(str,Enum):
    EXPLORE_TASK="explore_task"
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
    uncertainty:Optional[str]=None
    repair_verdict:Optional[Literal["confirmed","false_positive","uncertain"]]=None

class AgentAction(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    operation:Literal["EXECUTE_TASK_WAYPOINT","REQUEST_SURVEY","REQUEST_SAM_DETECTION",
        "REQUEST_ENTITY_REVIEW","REQUEST_SPATIAL_UNDERSTANDING","NAVIGATE_TO_VIEWPOINT",
        "REQUEST_PORTAL_VERIFICATION","COMPLETE_GLOBAL_COVERAGE",
        "REQUEST_FREEZE_AUDIT","STOP","BLOCKED"]
    target_id:Optional[str]=None
    purpose:str=Field(min_length=1,max_length=200)
    target_knowledge_gap:Optional[str]=None
    target_new_gap_index:Optional[int]=Field(default=None,ge=0)
    expected_evidence:list[str]=Field(default_factory=list,max_length=8)
    reason:str=Field(min_length=1,max_length=1000)
    observations:ObservationNotes=Field(default_factory=ObservationNotes)

class Proposal(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    evidence_refs:list[str]=Field(min_length=1,max_length=8)
    status:Literal["candidate","inferred","uncertain"]="candidate"

class SceneUnderstanding(Proposal):
    region_action:Literal["create_candidate","update_existing","same_region","uncertain"]="uncertain"
    region_id:Optional[str]=None
    region_category:Optional[str]=None
    perspective:Literal["camera_inside_candidate","visible_only"]="visible_only"
    features:list[str]=Field(default_factory=list,max_length=3)
    boundary_hypotheses:list[str]=Field(default_factory=list,max_length=4)
    adjacent_region_ids:list[str]=Field(default_factory=list,max_length=6)

class EntityAssociationProposal(Proposal):
    category:str
    candidate_entity_ids:list[str]=Field(default_factory=list,max_length=8)
    hypothesis:Literal["new_candidate","possible_match","ambiguous"]
    requires_detection:bool=False

class SpatialRelationProposal(Proposal):
    subject_id:str
    relation:Literal["object_region","region_portal","connects","near","visible_from"]
    object_id:str

class PortalProposal(Proposal):
    portal_id:Optional[str]=None
    opening_description:str=Field(min_length=1,max_length=200)
    candidate_region_ids:list[str]=Field(default_factory=list,max_length=2)
    region_proposal_indices:list[int]=Field(default_factory=list,max_length=2)
    threshold_pixels:dict[str,list[float]]=Field(default_factory=dict)

class MapUpdateProposal(Proposal):
    target_id:str
    operation:Literal["add_semantic_evidence","request_review"]
    reason:str=Field(min_length=1,max_length=300)

class LandmarkCandidate(Proposal):
    landmark_id:Optional[str]=None
    region_id:Optional[str]=None
    region_proposal_index:Optional[int]=Field(default=None,ge=0,le=6)
    matched_entity_id:Optional[str]=None
    image_points:dict[str,list[float]]=Field(default_factory=dict)
    correct_existing:bool=False
    candidate_entity_ids:list[str]=Field(default_factory=list,max_length=8)
    visual_attributes:list[str]=Field(default_factory=list,max_length=8)
    visual_description:str=Field(default="observed object",min_length=1,max_length=250)
    proposed_category:str=Field(min_length=1,max_length=100)
    navigation_role:Literal["instruction_target","distinctive_region_cue","route_landmark","spatial_anchor","none"]="none"
    importance:Literal["high","medium","low"]="low"
    reason:str=Field(default="visually observed object",min_length=1,max_length=300)
    visibility:Literal["clear","partial","occluded","uncertain"]="uncertain"
    confidence:Optional[float]=Field(default=None,ge=0.,le=1.)
    requested_detection:bool=False
    requested_viewpoint:Optional[str]=None

    @model_validator(mode="after")
    def fill_short_object(self):
        if "visual_description" not in self.model_fields_set:self.visual_description=self.proposed_category
        return self

class PerceptionRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    tool:Literal["sam","entity_review","spatial_understanding","portal_verification"]
    frame_refs:list[str]=Field(min_length=1,max_length=8)
    vocabulary_tier:Literal["core","extended","full"]="core"
    requested_categories:list[str]=Field(default_factory=list,max_length=30)
    target_entity_ids:list[str]=Field(default_factory=list,max_length=8)
    target_region_ids:list[str]=Field(default_factory=list,max_length=8)
    target_portal_ids:list[str]=Field(default_factory=list,max_length=8)
    reason:str=Field(min_length=1,max_length=300)

class ObservationRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    target_id:str
    expected_knowledge:str=Field(min_length=1,max_length=300)

class TaskProgressAssessment(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    completed:list[str]=Field(default_factory=list,max_length=8)
    remaining:list[str]=Field(default_factory=list,max_length=8)
    possible_goal:bool=False

class KnowledgeGapProposal(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    gap_id:Optional[str]=None
    kind:Literal["region","landmark","entity","portal","relation","approach","task","viewpoint"]
    description:str=Field(min_length=1,max_length=300)
    importance:Literal["high","medium","low"]="high"
    status:Literal["pending","resolved","blocked"]="pending"
    evidence_refs:list[str]=Field(min_length=1,max_length=8)

class SufficiencyDimension(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    status:Literal["sufficient","insufficient","uncertain"]
    reason:str=Field(min_length=1,max_length=500)
    observed_facts:list[str]=Field(default_factory=list,max_length=12)
    unresolved_areas:list[str]=Field(default_factory=list,max_length=12)
    evidence_refs:list[str]=Field(min_length=1,max_length=8)

class RoomExplorationDecision(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    room_id:Optional[str]=None
    room_understanding:str=Field(min_length=1,max_length=500)
    region_category:Optional[str]=None
    distinguishing_features:list[str]=Field(default_factory=list,max_length=8)
    important_landmarks:list[LandmarkCandidate]=Field(default_factory=list,max_length=12)
    important_entities:list[str]=Field(default_factory=list,max_length=16)
    important_relations:list[str]=Field(default_factory=list,max_length=16)
    portal_assessments:list[str]=Field(default_factory=list,max_length=8)
    unresolved_knowledge:list[KnowledgeGapProposal]=Field(default_factory=list,max_length=12)
    object_visibility_assessment:SufficiencyDimension
    traversable_space_assessment:SufficiencyDimension
    exploration_status:Literal["continue","sufficient","blocked"]
    sufficiency_reason:str=Field(min_length=1,max_length=500)
    resolved_knowledge_refs:list[str]=Field(default_factory=list,max_length=24)
    evidence_refs:list[str]=Field(min_length=1,max_length=8)
    next_observation_goal:Optional[str]=None
    candidate_viewpoint_id:Optional[str]=None
    expected_evidence:list[str]=Field(default_factory=list,max_length=8)
    perception_requests:list[PerceptionRequest]=Field(default_factory=list,max_length=4)

class RoomKnowledgeSummary(BaseModel):
    room_id:str
    status:str
    phase:str="ENTERED"
    region_id:Optional[str]=None
    task_ids:list[str]=Field(default_factory=list)
    pending_observation:Optional[dict[str,Any]]=None
    last_observation:Optional[dict[str,Any]]=None
    resume_task_subgoal:Optional[dict[str,Any]]=None
    completion_decision_id:Optional[str]=None
    region_category:Optional[str]=None
    region_features:list[str]=Field(default_factory=list)
    evidence_refs:list[str]=Field(default_factory=list)
    landmarks:dict[str,Any]=Field(default_factory=dict)
    entity_candidates:dict[str,Any]=Field(default_factory=dict)
    portals:dict[str,Any]=Field(default_factory=dict)
    spatial_relations:dict[str,Any]=Field(default_factory=dict)
    knowledge_gaps:dict[str,Any]=Field(default_factory=dict)
    observed_view_sectors:list[dict[str,Any]]=Field(default_factory=list)
    object_visibility_assessment:Optional[SufficiencyDimension]=None
    traversable_space_assessment:Optional[SufficiencyDimension]=None
    last_assessed_revision:int=0

class IdentityMerge(BaseModel):
    """Explicit GPT judgment that two previously registered semantic IDs are one."""
    model_config=ConfigDict(extra="forbid",strict=True)
    kind:Literal["region","landmark","portal"]
    keep_id:str
    merge_id:str
    reason:str=Field(min_length=1,max_length=300)
    evidence_refs:list[str]=Field(min_length=1,max_length=8)

class BoundaryEdit(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    op:Literal["add","update","remove","confirm"]
    id:Optional[str]=None
    ref:Optional[str]=None
    kind:Optional[Literal["doorway","functional"]]=None
    sides:list[str]=Field(default_factory=list,max_length=2)
    points:list[list[float]]=Field(default_factory=list,max_length=6)

    @model_validator(mode="after")
    def check_stroke(self):
        if self.op in {"add","update"}:
            if not self.ref or not self.kind or len(self.points)<2 or any(
                len(p)!=2 or any(not 0<=v<=1 for v in p) for p in self.points):
                raise ValueError("mark 2-6 normalized RGB points")
        elif self.points or self.ref or self.kind or self.sides:
            raise ValueError("confirm/remove require only op and id")
        return self


class JointMappingDecision(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    navigation:AgentAction
    observe_after_m:Optional[float]=Field(default=None,ge=.25,allow_inf_nan=False)
    boundary_edits:list[BoundaryEdit]=Field(default_factory=list,max_length=6)
    scene_understanding:Optional[SceneUnderstanding]=None
    region_updates:list[SceneUnderstanding]=Field(default_factory=list,max_length=6)
    identity_merges:list[IdentityMerge]=Field(default_factory=list,max_length=8)
    landmark_discovery:list[LandmarkCandidate]=Field(default_factory=list,max_length=64)
    entity_associations:list[EntityAssociationProposal]=Field(default_factory=list,max_length=16)
    spatial_relations:list[SpatialRelationProposal]=Field(default_factory=list,max_length=16)
    portal_proposals:list[PortalProposal]=Field(default_factory=list,max_length=8)
    map_updates:list[MapUpdateProposal]=Field(default_factory=list,max_length=16)
    perception_requests:list[PerceptionRequest]=Field(default_factory=list,max_length=4)
    observation_request:Optional[ObservationRequest]=None
    room_exploration:Optional[RoomExplorationDecision]=None
    task_progress:TaskProgressAssessment
    unresolved_questions:list[str]=Field(default_factory=list,max_length=8)
    decision_summary:str=Field(min_length=1,max_length=500)

    @model_validator(mode="after")
    def check_observation_pause(self):
        if self.observe_after_m is not None and (
            self.navigation.operation != "EXECUTE_TASK_WAYPOINT" or self.observation_request is not None
        ):
            raise ValueError("observe_after_m requires an ordinary task waypoint")
        return self
