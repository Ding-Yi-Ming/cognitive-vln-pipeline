"""Small, visual-evidence-bound semantic memories, not geometric waypoints."""
from collections import defaultdict
from math import dist


def observations_from_traces(traces):
    for trace in traces:
        for decision in trace.get("decisions",[]):
            choice=decision.get("choice",{})
            for view, texts in choice.get("memory_cues",{}).items():
                yield f'{decision["frame"]}:{view}',texts
            for view,texts in choice.get("survey_memory_cues",{}).items():
                captured=(decision.get("route_survey") or {}).get("frames",{}).get(view)
                if captured: yield f'{captured}:front',texts


def bind_memory(text, refs, observer, source):
    views=[v for ref in dict.fromkeys(refs) if (v:=observer.viewpoint(ref))]
    anchors=list(dict.fromkeys(v["node"] for v in views))
    if not anchors: return None
    regions=list(dict.fromkeys(r for n in anchors for r in observer.nodes[n]["regions"]))
    return {"text":text.strip(),"nodes":anchors,"regions":regions,"views":views,
            "evidence_refs":list(dict.fromkeys(v["frame"] for v in views)),"source":source,
            "status":"observed_semantic_description"}


def collect_memories(traces,observer):
    records={};by_text=defaultdict(list)
    for ref,texts in observations_from_traces(traces):
        for text in texts:
            row=bind_memory(text,[ref],observer,"gpt_mapping_cue")
            if row is None: continue
            key=" ".join(text.casefold().split())
            ident=next((i for i in by_text[key] if any(dist(observer.nodes[a]["position"],observer.nodes[b]["position"])<=.8
                for a in row["nodes"] for b in records[i]["nodes"])),None)
            if ident is None:
                ident=f"memory_{len(records):04d}";by_text[key].append(ident);records[ident]=row
            else:
                records[ident]=bind_memory(text,[*records[ident]["evidence_refs"],ref],observer,"gpt_mapping_cue")
    return records


def apply_memory_updates(records,updates,observer):
    for ident,patch in updates.items():
        if patch["status"]=="rejected":
            if ident in records:
                records[ident]={**records[ident],"status":"rejected","review_evidence":patch["evidence_refs"]}
            continue
        bound=bind_memory(patch["text"],patch["evidence_refs"],observer,"gpt_review")
        if bound is not None:
            records[ident]=bound
    return records
