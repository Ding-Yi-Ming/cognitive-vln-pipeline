"""Deterministic triggers from measured motion, not GPT-generated coordinates."""
from dataclasses import dataclass
from math import dist

@dataclass(frozen=True)
class CognitionEvent:
    event_type:str
    reasons:tuple[str,...]
    requires_joint_cognition:bool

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

    def due(self,*,position,heading,now):
        if self.last is None:return True
        old=self.last
        return (dist(position,old[1])>=self.distance or now-old[3]>=self.interval or
                abs((heading-old[2]+180)%360-180)>=self.heading)

    def detect(self,*,task,position,heading,now,signals=(),needs_navigation=False):
        key=(task,tuple(position),float(heading),float(now))
        causes=[]
        if self.last is None or self.last[0]!=task:
            causes.append("TASK_START")
            self.signals.clear()
        else:
            old=self.last
            if abs((heading-old[2]+180)%360-180)>=self.heading:
                causes.append("VIEWPOINT_CHANGE")
            if dist(position,old[1])>=self.distance or now-old[3]>=self.interval:
                causes.append("PERIODIC_COGNITION")
        for kind,identifier in signals:
            signal=(kind,identifier)
            if signal not in self.signals:
                causes.append(kind)
                self.signals.add(signal)
        if needs_navigation and not causes:causes.append("NAVIGATION_REPLAN")
        if causes:self.last=key
        return CognitionEvent(causes[0] if causes else "CONTINUE_APPROVED_MOTION",
                              tuple(dict.fromkeys(causes)),bool(causes))
