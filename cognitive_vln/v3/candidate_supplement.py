"""Experimental additive, variable-length candidate retrieval using optional retrieval models.

A score gap is a retrieval heuristic, not a calibrated probability of success.
The primary planner always runs first and owns its candidates and action IDs.
"""
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from ..io import file_digest
from .candidate_ranker import query_text, passage_text, EttinRanker

MODEL_ID = "minishlab/blink-8M-int8"
REVISION = "77b76fc18377f652b55eced0e361fe17f72ea71d"
FILES = ("tokenizer.json", "model.safetensors", "config.json")
PROTOCOL = "tiny_adaptive_clause_supplement_v2"
STATIC_MODELS = {
    "blink-8m-int8": (MODEL_ID, REVISION),
    "potion-2m": ("minishlab/potion-base-2M", "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"),
    "potion-4m": ("minishlab/potion-base-4M", "9b3cff412d30be9ae8603fe10224c224f3401869"),
}
RERANKER_SUPPLEMENT = "qwen3-reranker-4b"
SUPPLEMENT_MODELS = (*STATIC_MODELS, "ettin-17m", RERANKER_SUPPLEMENT)
# Relative peak-to-median gap; not a fixed number of nodes.
# Frozen-map pilot selected .15; keep earlier values available for reproducible ablations.
DEFAULT_GAP = .15
ACTION_LABELS = "ABCDEFGHIJKLMNOP"

_ACTIONS = r'walk|go|move|head|turn|veer|take|continue|follow|pass|cross|enter|exit|leave|stop|wait|stand|proceed|return|keep|step|bear'
_BREAK = re.compile(r'[.!?;]+|(?:,\s*)?\b(?:and\s+then|then|afterwards)\b\s*|(?:,\s*)?\band\s+(?=(?:'+_ACTIONS+r')\b)|,\s*(?=(?:'+_ACTIONS+r')\b)', re.IGNORECASE)
_NO_DESTINATION = re.compile(r'^(?:stop|wait|stand)(?:\s+(?:right\s+)?(?:here|there))?$', re.IGNORECASE)


def split_instruction(instruction):
    pieces = [p.strip(' ,') for p in _BREAK.split(instruction.strip()) if p.strip(' ,')]
    return [p for p in pieces if not _NO_DESTINATION.fullmatch(p)]


class BlinkSupplement:
    """Static encoder with Blink as the backwards-compatible default."""
    def __init__(self, directory, *, gap=DEFAULT_GAP, strategy="clauses", model_name="blink-8m-int8"):
        from model2vec import StaticModel
        if not 0 <= gap <= 1:
            raise ValueError("gap must be in [0,1]")
        if strategy not in {"full", "clauses"}:
            raise ValueError("unknown candidate supplement strategy")
        root = Path(directory)
        for f in FILES:
            if not (root/f).is_file():
                raise FileNotFoundError(root/f)
        self.model = StaticModel.from_pretrained(root)
        self.gap = gap
        self.strategy = strategy
        model_id,revision=STATIC_MODELS[model_name]
        self.meta = {"model": model_id, "revision": revision, "protocol": PROTOCOL,
                     "gap": gap, "strategy": strategy, "files_sha256": {f:file_digest(root/f) for f in FILES}}

    def score(self, query, passages):
        vectors = self.model.encode([query, *passages], normalize=True)
        return vectors[1:] @ vectors[0]



class RerankerSupplement:
    """Use a separate resident model process; preserve native additive selection."""
    def __init__(self, worker, *, gap=DEFAULT_GAP, strategy="clauses"):
        if worker is None:
            raise ValueError("Reranker candidate retrieval requires its dedicated model worker")
        if not 0 <= gap <= 1 or strategy not in {"full", "clauses"}:
            raise ValueError("invalid candidate supplement settings")
        self.worker, self.gap, self.strategy = worker, gap, strategy
        self.meta = {"model": "Qwen/Qwen3-Reranker-4B", "protocol": PROTOCOL,
                     "gap": gap, "strategy": strategy, "encoder_worker": worker.meta}
        self.calls = 0
        self.input_tokens = 0
        self.seconds = 0.

    def score(self, query, passages):
        row = self.worker.call({"query": query, "passages": list(passages)})
        scores = np.asarray(row["scores"], dtype=float)
        if scores.shape != (len(passages),) or not np.isfinite(scores).all():
            raise ValueError("Reranker returned missing/nonfinite scores")
        if row.get("output_tokens") != 0:
            raise ValueError("Reranker must not generate tokens")
        self.calls += 1
        self.input_tokens += int(row["input_tokens"])
        self.seconds += float(row["seconds"])
        return scores


def load_supplement(name, directory, *, gap=DEFAULT_GAP, strategy="clauses", worker=None):
    """Same additive policy for all retrieval backends; never invoke replacement."""
    if name == RERANKER_SUPPLEMENT:
        return RerankerSupplement(worker, gap=gap, strategy=strategy)
    if name in STATIC_MODELS:
        return BlinkSupplement(directory,gap=gap,strategy=strategy,model_name=name)
    if name=="ettin-17m":
        if not 0<=gap<=1 or strategy not in {"full","clauses"}:
            raise ValueError("invalid candidate supplement settings")
        model=EttinRanker(directory)
        model.gap=gap
        model.strategy=strategy
        model.meta={**model.meta,"protocol":PROTOCOL,"gap":gap,"strategy":strategy}
        return model
    raise ValueError(f"unknown supplement {name}")


def rank_clauses(ranker, instruction, query, nodes, passages, *, gap=DEFAULT_GAP, strategy="clauses"):
    """Keep all close-to-peak scores for each clause; none on flat score pools."""
    instruction = instruction.strip()
    prefix = "Navigation instruction: " + instruction
    if not query.startswith(prefix + " Current region: "):
        raise ValueError("missing shared task context")
    if not 0 <= gap <= 1 or len(nodes) != len(passages) or len(set(nodes)) != len(nodes):
        raise ValueError("invalid candidate pool or score gap")
    context = query[len(prefix):]
    if strategy not in {"full", "clauses"}:
        raise ValueError("unknown candidate supplement strategy")
    clauses = split_instruction(instruction)
    if strategy == "full" and clauses:
        clauses = [instruction]
    rows = []
    if not nodes:
        return rows
    for i, clause in enumerate(clauses):
        q = "Navigation instruction: " + clause
        if i:
            # Linguistic context only; not a claim the earlier action occurred.
            q += ". Previous instruction step: " + clauses[i-1]
        scores = np.asarray(ranker.score(q+context, passages), dtype=float)
        if scores.shape != (len(nodes),) or not np.isfinite(scores).all():
            raise ValueError("supplement yielded missing or non-finite scores")
        order = sorted(range(len(nodes)), key=lambda j: (-scores[j], nodes[j]))
        peak, median = float(scores[order[0]]), float(np.median(scores))
        mad = float(np.median(np.abs(scores-median)))
        threshold = peak-gap*(peak-median)
        # A singleton has no competing alternatives; retain the only one if
        # its score is positive. A constant multi-node pool is not informative.
        informative = (peak > 0 if len(nodes)==1 else peak > median+max(1e-7, 1.4826*mad))
        eligible = [j for j in order if scores[j]>=threshold] if informative else []
        if gap == 0:
            eligible = eligible[:1]
        rows.append({"clause":clause,"query":q+context,"peak":peak,"median":median,
                     "mad":mad,"threshold":threshold,
                     "eligible":[{"goal":nodes[j],"score":float(scores[j])} for j in eligible]})
    return rows


def supplement_ids(clauses, original, capacity, previous=()):
    """Dedup and interleave early/final/middle clauses, never refill weak scores."""
    if capacity <= 0:
        return []
    order = list(clauses)
    if len(order)>2:
        order = [order[0],order[-1],*order[1:-1]]
    seen = set(original) | set(previous)
    queues = [iter(r["goal"] for r in clause["eligible"]) for clause in order]
    selected = []
    while len(selected)<capacity:
        changed = False
        for queue in queues:
            node = next((n for n in queue if n not in seen),None)
            if node is None:
                continue
            selected.append(node)
            seen.add(node)
            changed = True
            if len(selected)>=capacity:
                break
        if not changed:
            break
    return selected


def propose(ranker, planner, current, instruction, history, pool, baseline, previous):
    start = perf_counter()
    original = [o["goal"] for o in baseline]
    capacity = max(0,len(ACTION_LABELS)-len(baseline))
    nodes = [o["goal"] for o in pool]
    log = {"protocol":PROTOCOL,"pool_size":len(pool),"base_action_count":len(baseline),
           "base_action_ids":[o["id"] for o in baseline],"base_goals":original,
           "capacity":capacity,"gap":getattr(ranker,"gap",DEFAULT_GAP),
           "strategy":getattr(ranker,"strategy","clauses")}
    if isinstance(ranker,RerankerSupplement):
        before=(ranker.calls,ranker.input_tokens,ranker.seconds)
    clauses = rank_clauses(ranker,instruction,query_text(planner,instruction,current,history),
                           nodes,[passage_text(planner,o) for o in pool],gap=log["gap"],strategy=log["strategy"]) if capacity else []
    additions = supplement_ids(clauses,original,capacity,previous)
    elapsed=perf_counter()-start
    if isinstance(ranker,RerankerSupplement):
        log["reranker_candidate_scoring"]={"calls":ranker.calls-before[0],
            "input_tokens":ranker.input_tokens-before[1],"output_tokens":0,
            "model_seconds":ranker.seconds-before[2]}
    return additions,{**log,"clauses":clauses,"supplement_goals":additions,"score_seconds":elapsed,"seconds":elapsed}

