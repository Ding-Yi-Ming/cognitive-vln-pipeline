"""Logical image requests and measured transport usage, not estimated billing."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from time import monotonic
import fcntl,json

_CURRENT=ContextVar("mapping_token_request",default=None)
_MODEL_METRICS=ContextVar("mapping_model_metrics",default=None)

@contextmanager
def model_request_metrics(metrics):
    """Out-of-band audit counters. Never serialize into the model prompt."""
    token=_MODEL_METRICS.set(metrics)
    try:yield
    finally:_MODEL_METRICS.reset(token)

def text_estimate(text):
    """Explicitly a UTF-8 byte heuristic, not a model tokenizer or billed usage."""
    return (len(text.encode("utf-8"))+3)//4

def context_metrics(full,projected):
    audit=full.get("sensor_frontier_audit") or {}
    fields=lambda c:{k:text_estimate(json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)) for k,v in c.items()}
    return {"frontier_count_raw":audit.get("raw_frontier_count"),
            "primary_count":audit.get("primary_goal_count"),
            "alternate_count":audit.get("alternate_viewpoint_count"),
            "diagnostic_count":audit.get("diagnostic_goal_count"),
            "native_frontier_count":len(full.get("frontier_catalog",[])),
            "model_frontier_count":len(projected.get("frontier_catalog",[])),
            "model_observation_candidate_count":len(projected.get("observation_candidates",[])),
            "native_operation_count":len(full.get("operation_catalog",[])),
            "model_operation_count":len(projected.get("operation_catalog",[])),
            "native_route_count":len(full.get("known_frontier_routes",[])),
            "model_route_count":len(projected.get("known_frontier_routes",[])),
            "native_viewpoint_count":sum(len(r.get("goal_viewpoints",[])) for r in full.get("frontier_catalog",[])),
            "model_viewpoint_count":sum(r.get("direction_xz") is not None for r in projected.get("observation_candidates",[])),
            "model_evidence_ref_count":len(set(projected.get("joint_evidence_refs",[]))),
            "estimate_method":"utf8_bytes_divided_by_4_not_tokenizer",
            "full_field_text_estimates":fields(full),"model_field_text_estimates":fields(projected)}


def _hash(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()

def deduplicate_images(images):
    seen={};unique=[];aliases=[]
    for path in images:
        key=_hash(path)
        if key in seen:
            aliases.append({"duplicate":str(path),"representative":str(seen[key]),"sha256":key})
        else:seen[key]=path;unique.append(path)
    return unique,aliases

def provider_image_tokens(usage):
    if not isinstance(usage,dict):return None
    details=usage.get("input_tokens_details") or usage.get("prompt_tokens_details")
    return details.get("image_tokens") if isinstance(details,dict) else None

def _usage(row):
    u=row.get("usage")
    if not isinstance(u,dict):return None
    inp=u.get("prompt_tokens",u.get("input_tokens"))
    out=u.get("completion_tokens",u.get("output_tokens"))
    details=u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached=details.get("cached_tokens",u.get("cache_read_input_tokens"))
    return {"input_tokens":inp,"output_tokens":out,"cache_read_tokens":cached}

def summarize(rows):
    requests={r["request_id"]:r for r in rows if r["event"]=="request"}
    transport=[r for r in rows if r["event"]=="transport"]
    actual=[r for r in transport if r.get("status") in {"ok","failed"}]
    hashes=set();repeats=0;count=0;purposes=set();same_purpose=0
    phases=defaultdict(lambda:{"requests":0,"input_tokens":0,"output_tokens":0,"usage_missing":0})
    tasks=defaultdict(lambda:{"requests":0,"input_tokens":0,"output_tokens":0,"usage_missing":0})
    regions=defaultdict(lambda:{"requests":0,"input_tokens":0,"output_tokens":0,"usage_missing":0})
    inp=out=cached=missing=cache_missing=0
    by_event=defaultdict(lambda:{"requests":0,"input_tokens":0,"output_tokens":0})
    request_input=defaultdict(int)
    incomplete=set()
    for req in requests.values():
        for reason in req.get("trigger_reasons") or ["unspecified"]:by_event[reason]["requests"]+=1
    for req in requests.values():
        for image in req["images"]:
            key=image["sha256"];count+=1
            repeats+=key in hashes;hashes.add(key)
            scope=(req["purpose"],req.get("task"),req.get("region_id"),key)
            same_purpose+=scope in purposes;purposes.add(scope)
        phases[req["phase"]]["requests"]+=1
        if req.get("task") is not None:tasks[req["task"]]["requests"]+=1
        if req.get("region_id") is not None:regions[req["region_id"]]["requests"]+=1
    for row in actual:
        req=requests.get(row["request_id"],{})
        buckets=[phases[req.get("phase","unknown")]]
        if req.get("task") is not None:buckets.append(tasks[req["task"]])
        if req.get("region_id") is not None:buckets.append(regions[req["region_id"]])
        u=_usage(row)
        if not u or type(u["input_tokens"]) is not int or type(u["output_tokens"]) is not int:
            missing+=1;incomplete.add(row["request_id"])
            for b in buckets:b["usage_missing"]+=1
            continue
        inp+=u["input_tokens"];out+=u["output_tokens"]
        request_input[row["request_id"]]+=u["input_tokens"]
        for reason in req.get("trigger_reasons") or ["unspecified"]:
            by_event[reason]["input_tokens"]+=u["input_tokens"];by_event[reason]["output_tokens"]+=u["output_tokens"]
        if type(u["cache_read_tokens"]) is int:cached+=u["cache_read_tokens"]
        else:cache_missing+=1
        for b in buckets:
            b["input_tokens"]+=u["input_tokens"];b["output_tokens"]+=u["output_tokens"]
    measured=sorted(v for k,v in request_input.items() if k not in incomplete)
    def percentile(p):
        return measured[max(0,min(len(measured)-1,int(__import__("math").ceil(p*len(measured)))-1))] if measured else None
    waits=[r["elapsed_seconds"] for r in rows if r["event"]=="request_end"]
    attempts=[r for r in rows if r["event"]=="information_decision"]
    grouped=defaultdict(list)
    for row in attempts:grouped[row["decision_id"]].append(row)
    decisions=[group[-1] for group in grouped.values()]
    completed=[r for r in decisions if r.get("outcome")=="validated"]
    decision_usage=defaultdict(lambda:{"initial_input_tokens":0,"final_call_input_tokens":0,"usage_missing":False})
    for req_id,req in requests.items():
        meta=req.get("projection_metrics") or {}
        decision_id=meta.get("decision_id")
        if not decision_id:continue
        bucket=decision_usage[decision_id]
        if req_id not in request_input or req_id in incomplete:bucket["usage_missing"]=True
        bucket["initial_input_tokens" if meta.get("information_round")=="initial" else "final_call_input_tokens"]+=request_input.get(req_id,0)
    for value in decision_usage.values():
        value["supplement_input_tokens"]=value["final_call_input_tokens"]
        value["total_decision_input_tokens"]=value["initial_input_tokens"]+value["final_call_input_tokens"]
    totals={k:sum(v[k] for v in decision_usage.values()) for k in
            ("initial_input_tokens","supplement_input_tokens","final_call_input_tokens","total_decision_input_tokens")}
    full_decisions=sorted(v["total_decision_input_tokens"] for v in decision_usage.values() if not v["usage_missing"])
    first=sum(len(group)==1 and group[0].get("decision_sufficient_first_pass",False) and
              group[0].get("outcome")=="validated" for group in grouped.values())
    after=sum(r.get("decision_sufficient_after_supplement",False) and r.get("outcome")=="validated" for r in decisions)
    information={"information_decisions":len(decisions),"validated_information_decisions":len(completed),
        "decision_sufficient_first_pass":first,"decision_sufficient_after_supplement":after,
        "first_pass_sufficient_rate":first/len(decisions) if decisions else None,
        "information_request_rate":sum(any(r.get("information_request_count") for r in group) for group in grouped.values())/len(decisions) if decisions else None,
        "average_supplement_rounds":sum(r.get("supplement_rounds",0) for r in attempts)/len(decisions) if decisions else None,
        "information_request_types":dict(__import__("collections").Counter(t for r in attempts for t in r.get("information_request_types",[]))),
        "information_attempts":len(attempts),"validated_blocked_decisions":sum(r.get("outcome")=="validated_blocked" for r in decisions),
        "decision_usage_measured_complete":len(full_decisions),"decision_usage_missing":sum(v["usage_missing"] for v in decision_usage.values()),
        "decision_input_tokens_p50":full_decisions[(len(full_decisions)-1)//2] if full_decisions else None,
        "decision_input_tokens_p90":full_decisions[max(0,__import__("math").ceil(.9*len(full_decisions))-1)] if full_decisions else None,
        **totals}
    information.update({k:sum(r.get(k,0) for r in attempts) for k in
        ("information_request_count","retrieval_hit_count","retrieval_missing_count","duplicate_request_count",
         "image_reuse_count","new_image_count","information_request_latency","decision_total_latency")})
    return {"information_protocol":information,
            "input_tokens_per_measured_request_p50":percentile(.5),"input_tokens_per_measured_request_p90":percentile(.9),
            "logical_wait_seconds":sum(waits),"logical_wait_measured_requests":len(waits),
            "tokens_by_trigger_nonexclusive":dict(by_event),
            "logical_gpt_requests":len(requests),"gpt_calls":len(actual),"local_cache_hits":sum(r.get("event_type")=="cache_hit" for r in transport),
            "input_tokens":inp,"output_tokens":out,"cache_read_tokens":cached,
            "usage_missing_calls":missing,"cache_read_usage_missing_calls":cache_missing,"usage_complete":missing==0,
            "image_inputs":count,"unique_image_hashes":len(hashes),"repeated_image_inputs":repeats,
            "context_json_chars_reported":sum(r.get("context_json_chars",0) for r in requests.values()),
            "context_chars_missing_requests":sum("context_json_chars" not in r for r in requests.values()),
            "same_task_region_purpose_repeated_images":same_purpose,
            "in_request_duplicate_images_removed":sum(len(r.get("aliases",[])) for r in requests.values()),
            "tokens_by_phase":dict(phases),"tokens_by_task":dict(tasks),"tokens_by_region":dict(regions),
            "offline_reanalysis_calls":sum(req["purpose"]=="joint_region_portal" for req in requests.values()),
            "image_counts_are_logical_requests_not_provider_transmissions":True,
            "tokens_are_reported_subtotals_not_estimates":True}

class TokenLedger:
    def __init__(self,root):
        self.root=Path(root);self.path=self.root/"token_ledger.jsonl"
    def append(self,row):
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with self.path.open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    @contextmanager
    def track(self,request_id,teacher,system,context,images,aliases,revision):
        manifest=[]
        from PIL import Image
        for path in images:
            with Image.open(path) as img:width,height=img.size
            manifest.append({"path":str(path),"sha256":_hash(path),"width":width,"height":height,
                             "role":"request_image"})
        self.append({"event":"request","request_id":request_id,"request_hash":teacher.request_hash(system,context,images),
                     "prompt_hash":sha256(system.encode()).hexdigest(),"model":teacher.request_settings(context)["model"],
                     "state_revision":revision,"phase":context.get("agent_phase") or context.get("phase") or "review",
                     "purpose":("joint_cognition" if context.get("cognition_event",{}).get("requires_joint_cognition") else "navigation_replan") if context.get("cognition_task_id") else context.get("phase") or "review","task":context.get("task"),"region_id":context.get("region_id"),
                     "cognition_task_id":context.get("cognition_task_id"),"input_evidence_ids":context.get("input_evidence_ids",[]),
                     "images":manifest,"aliases":aliases,
                     "context_json_chars":len(json.dumps(context,ensure_ascii=False,default=str,separators=(",",":"))),
                     "context_field_json_chars":{k:len(json.dumps(v,ensure_ascii=False,default=str,separators=(",",":"))) for k,v in context.items()},
                     "model_context_version":context.get("model_context_version"),
                     "projection_metrics":_MODEL_METRICS.get(),
                     "text_estimate_method":"utf8_bytes_divided_by_4_not_tokenizer",
                     "system_text_estimate":text_estimate(system),
                     "context_text_estimate":text_estimate(json.dumps(context,ensure_ascii=False,separators=(",",":"),allow_nan=False)),
                     # Model-specific image tokens must come from a provider or
                     # the matching official processor; never infer billing.
                     "image_tokens_provider":None,
                     "frontier_count":len(context.get("frontier_catalog",[])),
                     "operation_count":len(context.get("operation_catalog",[])),
                     "correction":bool(context.get("validation_feedback")),
                     "system_chars":len(system),
                     "trigger_reasons":context.get("cognition_event",{}).get("reasons",[]),
                     "exploration_registry_revision":context.get("exploration_registry_revision")})
        token=_CURRENT.set((self,request_id))
        start=monotonic()
        try:yield
        finally:
            _CURRENT.reset(token)
            self.append({"event":"request_end","request_id":request_id,"elapsed_seconds":monotonic()-start})
    def summary(self):
        if not self.path.is_file():return summarize([])
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
            rows=[json.loads(l) for l in self.path.read_text().splitlines() if l]
        return summarize(rows)

def record_transport(row):
    active=_CURRENT.get()
    if active is None or row["event"] not in {"response","cache_hit"}:return
    ledger,ident=active
    ledger.append({"event":"transport","request_id":ident,"event_type":row["event"],
                   "model":row.get("model"),"status":row.get("status"),"usage":row.get("usage"),
                   "usage_source":row.get("usage_source"),"images":row.get("images"),
                   "image_tokens_provider":provider_image_tokens(row.get("usage"))})
