"""Review reuse at the independent visual verdict boundary, not at a label guess."""
from copy import deepcopy
from ..mapping.processing_ledger import identity,file_hash

def active_review_ledger():
    from ..mapping.map_agent import active_agent
    agent=active_agent()
    return agent.processing_ledger if agent is not None else None

def _visual_context(value,images):
    if isinstance(value,list):return [_visual_context(x,images) for x in value]
    if isinstance(value,dict):
        return {("image_sha256" if k=="image" and type(v) is int else k):
                (file_hash(images[v-1]) if k=="image" and type(v) is int else _visual_context(v,images))
                for k,v in value.items()}
    return value

def review_fingerprint(row,refs,images,context,review_type,prompt,model,settings):
    observations=row.get("attributes",[])
    if not observations or any(not o.get("values",{}).get("raw_mask_id") for o in observations):
        # Historical polygon-only records are not proof of identical masks.
        return None
    masks=sorted(o["values"]["raw_mask_id"] for o in observations)
    fusion_revision=identity({"observations":sorted(observations,key=lambda o:o["values"]["raw_mask_id"]),
                              "position":row.get("position"),"localization_mode":row.get("localization_mode")})
    return identity({"protocol":"exact_mask_review_v6","raw_mask_ids":masks,"fusion_revision":fusion_revision,
                     "refs":refs,"visual_context":_visual_context(context,images),
                     "review_type":review_type,"prompt":prompt,"model":model,"settings":settings})

def reuse(ledger,key):
    if ledger is None or key is None:return None
    row=ledger.stage("reviews",key)
    if not row or row["status"]!="completed":return None
    return deepcopy(row["decision"])

def remember(ledger,key,decision,*,review_type,model,refs):
    if ledger is not None and key is not None:
        ledger.record_stage("reviews",key,"completed",{"decision":decision,"review_type":review_type,
                             "reviewer_model":model,"evidence_refs":refs})

def restrict_context(context,images,remaining):
    """Remove reused entities' images, preserving every surviving image index."""
    sub={k:deepcopy(context[k]) for k in remaining}
    used=set()
    def walk(value,modify=False):
        if isinstance(value,dict):
            for k,v in value.items():
                if k=="image" and type(v) is int:
                    if not 1<=v<=len(images):raise ValueError("invalid review image index")
                    if modify:value[k]=remap[v]
                    else:used.add(v)
                else:walk(v,modify)
        elif isinstance(value,list):
            for v in value:walk(v,modify)
    walk(sub)
    order=sorted(used);remap={v:i+1 for i,v in enumerate(order)}
    walk(sub,True)
    return sub,[images[i-1] for i in order]
