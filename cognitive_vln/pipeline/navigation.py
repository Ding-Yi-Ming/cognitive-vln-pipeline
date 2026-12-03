"""Navigation task data shared by the current pipeline."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Task:
    start: list
    rotation: list
    instruction: str
