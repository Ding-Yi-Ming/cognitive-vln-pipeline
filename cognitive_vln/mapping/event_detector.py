"""Deterministic triggers from measured motion, not GPT-generated coordinates."""
from dataclasses import dataclass
from math import dist
from hashlib import sha256
import json

@dataclass(frozen=True)
class CognitionEvent:
    event_type:str
    reasons:tuple[str,...]
    requires_joint_cognition:bool
    navigation_replan_required:bool=False
    event_fingerprint:str=""

    @property
    def spatial_cognition_required(self):
        return self.requires_joint_cognition

class EventDetector:
    def __init__(self,settings=None):
        cfg=settings or {}
        self.distance=float(cfg.get("max_cognition_distance_m",2.0))
        self.interval=float(cfg.get("max_cognition_interval_s",30.0))
        self.heading=float(cfg.get("pose_change_trigger_deg",45.0))
        if min(self.distance,self.interval,self.heading)<=0:
            raise ValueError("event thresholds must be positive")
        self.last=None
        self.signals=set()

    def due(self,*,position,heading,now,approved_route=False,signals=()):
        if any(signal not in self.signals for signal in signals):return True
        if approved_route:return False  # a clock or distance is not a new high-level problem
        if self.last is None:return True
        old=self.last
        return dist(position,old[1])>=self.distance or now-old[3]>=self.interval

    def detect(self,*,task,position,heading,now,signals=(),needs_navigation=False,approved_route=False):
        signals=tuple(signals)
        key=(task,tuple(position),float(heading),float(now))
        causes=[]
        if self.last is None or self.last[0]!=task:
            causes.append("TASK_START")
            self.signals.clear()
        else:
            old=self.last
            if not approved_route and (dist(position,old[1])>=self.distance or now-old[3]>=self.interval):
                causes.append("PERIODIC_COGNITION")
        for kind,identifier in signals:
            signal=(kind,identifier)
            if signal not in self.signals:
                causes.append(kind)
                self.signals.add(signal)
        cognition=bool(causes)
        if cognition:self.last=key
        if needs_navigation:causes.append("NAVIGATION_REPLAN")
        fingerprint=sha256(json.dumps([task, sorted(set(causes)), sorted((str(k),str(v)) for k,v in signals)],separators=(",",":")).encode()).hexdigest()
        return CognitionEvent(causes[0] if causes else "CONTINUE_APPROVED_MOTION",
                              tuple(dict.fromkeys(causes)),cognition,bool(needs_navigation),fingerprint)
