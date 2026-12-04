"""Historical map-only navigation policy, separate from the extended policy."""
import json
import re
from math import isfinite

from .map_only_retrieval import keywords


def shares_concept(text, label):
    return bool(keywords(text) & keywords(label))


def terminal_phrase(text):
    parts=[p.strip() for p in re.split(r"[.!?;]|\bthen\b",text,flags=re.I) if p.strip()]
    if not parts:
        return text
    # A trailing "stop" carries no landmark label. Keep the preceding spatial clause.
    tail=parts[-1]
    if len(keywords(tail))<1 and len(parts)>1:
        return parts[-2] + " " + tail
    return tail


def query_anchors(self, instruction):
    """Find map facts referred to by the text for granularity and candidate coverage."""
    phrase = terminal_phrase(instruction)
    regions = {rid for rid, region in self.regions.items() if shares_concept(phrase, region["category"])}
    objects = [entity for entity in self.entities.values()
               if shares_concept(phrase, " ".join([entity["name"], *entity["aliases"]])) and entity["targets"]]
    nodes = {t["node"] for obj in objects for t in obj["targets"]}
    regions.update(obj["region"] for obj in objects if obj["region"])
    if not nodes:
        nodes.update(n for rid in regions for n in self.regions[rid]["anchors"])
    return regions, nodes


def rank(worker, payload, options):
    ids = [row["id"] for row in options]
    request = {
        "ids": ids,
        "system": ("Select one action letter to follow the indoor instruction. Use the current context, "
                   "executed history, and routes. Choose STOP if you judge that the instruction is complete "
                   "at the current position, or REPLAN to request different executable options."),
        "prompt": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))+"\nBest letter:",
    }
    out = worker.call(request)
    logits = out["scores"]
    if set(logits) != set(ids) or not all(map(isfinite, logits.values())):
        raise ValueError("invalid Qwen response")
    selected = max(ids, key=logits.__getitem__)
    return selected, {"mode": "qwen_logits", "input": request, "rule": "raw_logit_argmax", **out}


