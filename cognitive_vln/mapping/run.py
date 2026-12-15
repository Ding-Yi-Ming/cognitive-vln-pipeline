"""A MappingRun owns one Agent and one store across acquisition and export."""
from pathlib import Path
from .map_agent import MapAgent,agent_context,capture_config_identity,settings,room_policy
from ..semantic.map_knowledge_state import MapKnowledgeState
from .map_agent_models import MapAgentPhase

class MappingRun:
    def __init__(self,root,config,sensor_protocol):
        from .exploration_goals import policy
        policy(config.get("mapping",{}))
        self.root=Path(root).resolve()
        self.agent=MapAgent(MapKnowledgeState(self.root/"agent",config["scene"],
            capture_config_identity(config),sensor_protocol),settings(config),room_policy(config))
        self._context=None

    def __enter__(self):
        self._context=agent_context(self.agent)
        self._context.__enter__()
        return self

    def __exit__(self,kind,error,traceback):
        try:
            if error is not None and self.agent.phase!=MapAgentPhase.DONE:
                self.agent.transition(MapAgentPhase.BLOCKED)
        finally:
            self._context.__exit__(kind,error,traceback)
        return False
