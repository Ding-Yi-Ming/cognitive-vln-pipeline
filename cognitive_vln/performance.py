"""Per-invocation mapping timing and actual provider token accounting."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .io import append_jsonl, write_json

_active = ContextVar("mapping_performance", default=None)
_stack = ContextVar("mapping_performance_stack", default=())

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def _count(value):
    return value if type(value) is int and value >= 0 else None

def normalize_usage(usage):
    """Do not estimate visual or reasoning tokens, or turn missing use into zero."""
    if not isinstance(usage, dict):
        usage = {}
    inp = _count(usage.get("prompt_tokens", usage.get("input_tokens")))
    out = _count(usage.get("completion_tokens", usage.get("output_tokens")))
    total = _count(usage.get("total_tokens"))
    detail = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = _count(detail.get("cached_tokens")) if isinstance(detail, dict) else None
    if cached is None:
        cached = _count(usage.get("cached_input_tokens"))
    output_detail = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    reasoning = _count(output_detail.get("reasoning_tokens")) if isinstance(output_detail, dict) else None
    if total is None and inp is not None and out is not None:
        total = inp + out
    if cached is not None and inp is not None and cached > inp:
        cached = None
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": total,
            "cached_input_tokens": cached, "uncached_input_tokens": inp-cached
            if inp is not None and cached is not None else None,
            "reasoning_tokens": reasoning}

def _emit(kind, **fields):
    state = _active.get()
    if state is None:
        return
    row = {"run_id": state["run_id"], "timestamp_utc": utc_now(), "event": kind,
           "stage": "/".join(x["name"] for x in _stack.get()), **fields}
    append_jsonl(state["root"] / "performance.jsonl", row)
    state["events"].append(row)

def record_gpt(summary):
    """Each actual attempt (even failed) or application cache hit, exactly once."""
    if _active.get() is not None:
        _emit("gpt", **{k: v for k, v in summary.items() if k != "event"},
              call_event=summary["event"])

def _gpt_totals(rows):
    attempts = [r for r in rows if r["call_event"] == "response"]
    cache = [r for r in rows if r["call_event"] == "cache_hit"]
    fields = normalize_usage(None)
    result = {"attempts": len(attempts), "cache_hits": len(cache),
              "successful_attempts": sum(r.get("status") == "ok" for r in attempts),
              "failed_attempts": sum(r.get("status") != "ok" for r in attempts),
              "api_seconds": round(sum(r.get("seconds", 0) for r in attempts
                                      if r.get("mode") == "api"), 6),
              "interactive_wait_seconds": round(sum(r.get("seconds", 0) for r in attempts
                                                   if r.get("mode") == "interactive"), 6),
              "token_usage_missing_attempts": sum(normalize_usage(r.get("usage"))["total_tokens"] is None
                                                  for r in attempts)}
    for key in fields:
        values = [normalize_usage(r.get("usage"))[key] for r in attempts]
        known = [v for v in values if v is not None]
        result[key] = sum(known) if len(known) == len(values) else None
        result["known_" + key] = sum(known)
        result[key + "_missing_attempts"] = len(values) - len(known)
    if result["input_tokens"] and result["cached_input_tokens"] is not None:
        result["input_cache_hit_rate"] = result["cached_input_tokens"]/result["input_tokens"]
    else:
        result["input_cache_hit_rate"] = None
    return result

def record_details(name, values):
    _emit("stage_details", name=name, values=values)

def _summary(state, status, seconds):
    events = state["events"]
    gpt = [r for r in events if r["event"] == "gpt"]
    by_phase = defaultdict(list)
    by_stage = defaultdict(list)
    for row in gpt:
        by_phase[row.get("phase") or row["stage"] or "unknown"].append(row)
        by_stage[row["stage"] or "unscoped"].append(row)
    return {"schema_version": 1, "run_id": state["run_id"], "command": state["command"],
            "status": status, "started_at_utc": state["started_at_utc"], "finished_at_utc": utc_now(),
            "wall_seconds": round(seconds, 6),
            "stages": [{k: r[k] for k in ("stage", "status", "wall_seconds", "exclusive_seconds")}
                       for r in events if r["event"] == "stage_end"],
            "stage_details": [{"stage": r["stage"], "name": r["name"], "values": r["values"]}
                              for r in events if r["event"] == "stage_details"],
            "gpt": _gpt_totals(gpt),
            "gpt_by_phase": {phase: _gpt_totals(rows) for phase, rows in sorted(by_phase.items())},
            "gpt_by_stage": {stage: _gpt_totals(rows) for stage, rows in sorted(by_stage.items())}}

@contextmanager
def run_metrics(root, command):
    """Start only after output-path validation. A resumed invocation has a fresh run ID."""
    if _active.get() is not None:
        yield
        return
    root = Path(root)
    state = {"root": root, "run_id": uuid4().hex, "command": command,
             "started_at_utc": utc_now(), "events": []}
    token = _active.set(state)
    start = perf_counter()
    status = "failed"
    try:
        _emit("run_start", command=command)
        yield
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        try:
            elapsed = perf_counter()-start
            _emit("run_end", status=status, wall_seconds=round(elapsed,6))
            summary = _summary(state, status, elapsed)
            write_json(root/"performance.json", summary)
            append_jsonl(root/"performance_runs.jsonl", summary)
            print(f"Mapping performance: {root/'performance.json'} ({elapsed:.2f}s)", flush=True)
        finally:
            _active.reset(token)

@contextmanager
def stage(name):
    if _active.get() is None:
        yield
        return
    parents = _stack.get()
    frame = {"name": name, "children": 0.0}
    token = _stack.set((*parents, frame))
    start = perf_counter()
    status = "failed"
    try:
        _emit("stage_start")
        yield
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        elapsed = perf_counter()-start
        if parents:
            parents[-1]["children"] += elapsed
        try:
            _emit("stage_end", status=status, wall_seconds=round(elapsed,6),
                  exclusive_seconds=round(max(0, elapsed-frame["children"]),6))
        finally:
            _stack.reset(token)

def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with stage(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate
