"""Task-conditioned evidence retrieval. Candidate IDs and their routes are never pruned here."""
from collections import Counter
import json
import re

from .semantic import relevance


def instruction_focus(text, state):
    parts=[item.strip() for item in re.split(r"[.!?;]|\bthen\b",text,flags=re.I) if item.strip()]
    target=parts[-1] if parts else text
    focus=parts[min(state.index,len(parts)-1)] if parts else text
    if not state.active and state.distance_m>=.75:
        focus=target
    return focus,target


class DecisionEvidenceRetriever:
    def __init__(self, config):
        self.config=config

    def choose(self,candidates,state,location,mode="dynamic"):
        if mode not in {"full","fixed","dynamic"}:
            raise ValueError("unknown retrieval mode")
        focus,target=instruction_focus(state.instruction,state)
        common=Counter()
        events={}
        for route in candidates:
            unique={}
            for event in route["evidence"]:
                key=(event["type"],event["label"],event.get("side"))
                unique.setdefault(key,event)
            events[route["id"]]=list(unique.values())
            common.update(unique.keys())
        summaries, kept, protected_count, preserved_count, duplicate_count, available = [],0,0,0,0,0
        drop_order=[]
        movements=sum(r["kind"]!="stop" for r in candidates)
        maximum=self.config["events_per_route"]
        for route in candidates:
            rid=route["id"]
            rows=events[rid]
            duplicate_count+=len(route["evidence"])-len(rows)
            available+=len(route["evidence"])
            scored=[]
            for event in rows:
                kind, label, side=event["type"],event["label"],event.get("side")
                text=" ".join([label,*event.get("aliases",[])])
                match=relevance(focus,text)
                final=relevance(target,text)
                phase=state.active
                stage=bool(phase and kind==phase.kind and (not phase.label or
                                                           relevance(phase.label,text) or phase.label==side))
                order=kind in {"enter_region","cross_portal","turn"}
                spatial=side and side in focus.lower()
                contrast=common[(kind,label,side)]<movements
                score=3*match+2*final+4*stage+1.15*order+.75*bool(spatial)+.6*contrast-.05*event["s_m"]
                essential=stage or match>0 and (order or final>0) or final>0 and kind in {
                    "enter_region","cross_portal","pass_landmark","visible_landmark"}
                scored.append((score,event,essential))
            required={id(e) for _,e,need in scored if need}
            protected_count+=len(required)
            if mode=="full":
                selected=rows
            elif mode=="fixed":
                selected=rows[:maximum]
            else:
                ranked=sorted(scored,key=lambda t:(-t[0],t[1]["s_m"],t[1]["label"]))
                selected=[e for _,e,need in ranked if need]
                selected.extend(e for score,e,need in ranked if not need and score>=1.05)
                # Preserve protected, task-compatible evidence even when the soft count budget is reached.
                selected=selected[:max(maximum,len(required))]
            preserved_count+=sum(id(e) in required for e in selected)
            kept+=len(selected)
            concise=[]
            for event in sorted(selected,key=lambda r:r["s_m"]):
                entity_text=event["label"]
                alias=next((a for a in event.get("aliases",[]) if relevance(focus,a)>relevance(focus,entity_text)),None)
                detail={"at_m":round(event["s_m"],1),"event":event["type"],"cue":alias or entity_text}
                if event.get("side"):
                    detail["side"]=event["side"]
                if event["status"] in {"view_bound","inferred"}:
                    detail["support"]=event["status"]
                concise.append(detail)
                if id(event) not in required:
                    drop_order.append((next(score for score,raw,_ in scored if raw is event),concise,detail))
            summary={"id":rid,"goal":route["goal"],"kind":route["kind"],
                     "direction":route["direction"],"m":round(route["distance_m"],1)}
            if route["kind"]=="stop":
                summary["stop_evidence"]=route["stop_evidence"]
            else:
                summary["region"]=route["regions"]
                summary["key_events"]=concise
                summary["repeated"]=bool(route["repeat"])
                summary["min_clearance_m"]=round(route["clearance"],2)
            summaries.append(summary)
        state_info=state.describe()
        payload={"instruction":state.instruction,"location":location,
                 "progress":{"completed":state_info["completed"],"active":state_info["active"],
                             "pending":max(0,state_info["total"]-state_info["completed"]),"focus":focus},
                 "choices":summaries}
        def size():
            return len(json.dumps(payload,ensure_ascii=False,separators=(",",":")))

        if mode=="dynamic":
            for _,row,event in sorted(drop_order,key=lambda r:r[0]):
                if size()<=self.config["details_char_budget"]:
                    break
                # Keep one cue per option, and never drop an instruction-compatible event.
                if len(row)>1:
                    row.remove(event)
                    kept-=1
        return payload,{"mode":mode,"candidate_ids":[x["id"] for x in summaries],
                        "original_events":available,"retained_events":kept,
                        "duplicate_events":duplicate_count,"protected_events":protected_count,
                        "retained_protected_events":preserved_count,
                        "soft_budget_chars":self.config["details_char_budget"],
                        "payload_chars":size()}
