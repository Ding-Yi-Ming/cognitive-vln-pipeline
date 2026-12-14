"""Phase names and compatibility mapping, independent of simulator dependencies."""
from enum import Enum

class MapAgentPhase(str,Enum):
    EXPLORE_TASK="explore_task"
    LOCAL_INSPECT="local_inspect"
    GLOBAL_COVERAGE="global_coverage"
    SPATIAL_UNDERSTANDING="spatial_understanding"
    ENTITY_REVIEW="entity_review"
    KNOWLEDGE_AUDIT="knowledge_audit"
    FREEZE="freeze"
    DONE="done"
    BLOCKED="blocked"

def legacy_phase(request):
    if request.get("phase")=="TASK":return MapAgentPhase.EXPLORE_TASK
    if request.get("phase")=="POST_TASK":
        return (MapAgentPhase.GLOBAL_COVERAGE if request.get("exploration_scope")=="global_completion"
                else MapAgentPhase.LOCAL_INSPECT)
    raise ValueError("unknown legacy mapping phase")
