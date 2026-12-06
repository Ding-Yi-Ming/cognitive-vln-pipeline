"""Experimental additive, variable-length candidate retrieval using tiny CPU models.

A score gap is a retrieval heuristic, not a calibrated probability of success.
The primary planner always runs first and retains its candidates. Unified Blink
may reorder movements before final action IDs are assigned.
"""
import re
from pathlib import Path
from time import perf_counter

import numpy as np

from ..io import file_digest
from .candidate_ranker import query_text, passage_text, EttinRanker
from .blink_recall import _records, decode_label_matches, select_unified_goals, PROTOCOL as ATOMIC_RECALL_PROTOCOL

MODEL_ID = "minishlab/blink-8M-int8"
REVISION = "77b76fc18377f652b55eced0e361fe17f72ea71d"
FILES = ("tokenizer.json", "model.safetensors", "config.json")
PROTOCOL = "tiny_adaptive_clause_supplement_v4_compact"
STATIC_MODELS = {
    "blink-8m-int8": (MODEL_ID, REVISION),
    "potion-2m": ("minishlab/potion-base-2M", "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"),
    "potion-4m": ("minishlab/potion-base-4M", "9b3cff412d30be9ae8603fe10224c224f3401869"),
}
SUPPLEMENT_MODELS = (*STATIC_MODELS, "ettin-17m")
# Relative peak-to-median gap; not a fixed number of nodes.
# Frozen-map pilot selected .15; keep earlier values available for reproducible ablations.
DEFAULT_GAP = .15
ACTION_LABELS = "ABCDEFGHIJKLMNOP"
# Includes STOP/REPLAN. Never truncate original rule candidates.
BLINK_TARGET_ACTIONS = 12
BLINK_MAX_ADDITIONS = 4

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
        if model_name == "blink-8m-int8":
            self.meta["atomic_recall_protocol"] = ATOMIC_RECALL_PROTOCOL

    def score(self, query, passages):
        vectors = self.model.encode([query, *passages], normalize=True)
        return vectors[1:] @ vectors[0]

    def score_many(self, queries, passages):
        """Encode unique evidence labels and all clauses in one batch."""
        vectors = self.model.encode([*queries, *passages], normalize=True)
        return vectors[:len(queries)] @ vectors[len(queries):].T


def load_supplement(name, directory, *, gap=DEFAULT_GAP, strategy="clauses"):
    """Same additive policy for all tiny encoders; never invoke replacement."""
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


def clause_queries(instruction, query, strategy):
    instruction = instruction.strip()
    prefix = "Navigation instruction: " + instruction
    if not query.startswith(prefix + " Current region: "):
        raise ValueError("missing shared task context")
    if strategy not in {"full", "clauses"}:
        raise ValueError("unknown candidate supplement strategy")
    context = query[len(prefix):]
    clauses = split_instruction(instruction)
    if strategy == "full" and clauses:
        clauses = [instruction]
    queries = []
    for i, clause in enumerate(clauses):
        q = "Navigation instruction: " + clause
        if i:
            q += ". Previous instruction step: " + clauses[i-1]
        queries.append(q+context)
    return clauses, queries


def rank_clauses(ranker, instruction, query, nodes, passages, *, gap=DEFAULT_GAP,
                 strategy="clauses", matrix=None):
    """Decode the historical route score band, unchanged, from a shared matrix."""
    if not 0 <= gap <= 1 or len(nodes) != len(passages) or len(set(nodes)) != len(nodes):
        raise ValueError("invalid candidate pool or score gap")
    clauses, queries = clause_queries(instruction, query, strategy)
    rows = []
    if not nodes:
        return rows
    batch = getattr(ranker, "score_many", None)
    if matrix is None:
        matrix = (batch(queries, passages) if queries and callable(batch)
                  else [ranker.score(q, passages) for q in queries])
    matrix = np.asarray(matrix, dtype=float) if queries else []
    if queries and matrix.shape != (len(queries), len(nodes)):
        raise ValueError("invalid batched route score matrix")
    for clause, q, raw in zip(clauses, queries, matrix):
        scores = np.asarray(raw, dtype=float)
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
        rows.append({"clause":clause,"query":q,"peak":peak,"median":median,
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
    query = query_text(planner,instruction,current,history)
    passages = [passage_text(planner,o) for o in pool]
    blink = getattr(ranker, "meta", {}).get("model") == MODEL_ID
    clauses, additions = [], []
    if blink and pool:
        started = perf_counter()
        audit = {"protocol": ATOMIC_RECALL_PROTOCOL}
        try:
            pieces, queries = clause_queries(instruction, query, log["strategy"])
            index = _records(planner, pool)
            labels = list(dict.fromkeys(r["label"] for r in index[1]))
            # One encoder, one joint score matrix. Slice the two evidence
            # views; never compare scores from different query types directly.
            if pieces:
                texts = [*passages, *labels]
                batch = getattr(ranker, "score_many", None)
                if callable(batch):
                    matrix = np.asarray(batch([*queries, *pieces], texts), dtype=float)
                    scoring_calls = 1
                else:
                    matrix = np.asarray([ranker.score(q, texts) for q in [*queries, *pieces]], dtype=float)
                    scoring_calls = 2*len(pieces)
                if matrix.shape != (2*len(pieces), len(texts)) or not np.isfinite(matrix).all():
                    raise ValueError("invalid unified Blink matrix")
                n = len(pieces)
                clauses = rank_clauses(ranker,instruction,query,nodes,passages,gap=log["gap"],
                                       strategy=log["strategy"],matrix=matrix[:n,:len(nodes)])
                atomic, stats = decode_label_matches(index, pieces, matrix[n:,len(nodes):], gap=log["gap"],
                    original=original, previous=previous)
            else:
                atomic, stats, scoring_calls = [], {"labels":len(labels)}, 0
            compact_capacity = max(0, min(capacity, BLINK_TARGET_ACTIONS-len(baseline),
                                          BLINK_MAX_ADDITIONS))
            # A requested replan may use the remaining letters for distinct
            # alternatives; normal decisions remain compact.
            if previous:
                compact_capacity = min(capacity, BLINK_MAX_ADDITIONS)
            additions, coverage = select_unified_goals(planner,current,instruction,history,
                pool,baseline,clauses,atomic,compact_capacity,previous,gap=log["gap"],
                reserve=int(len(baseline)<=BLINK_TARGET_ACTIONS and
                            compact_capacity < min(capacity, BLINK_MAX_ADDITIONS)))
            selected_atomic = [g for g in additions if coverage["sources"][g] == "atomic"]
            route_added = [g for g in additions if coverage["sources"][g] == "route"]
            audit.update(stats, scoring_calls=scoring_calls, status="ok", clauses=[{k:v for k,v in row.items() if k!="matches"} for row in atomic],
                         eligible_goals=len(supplement_ids(atomic,original,len(pool),previous)),
                         selected_goals=selected_atomic,
                         protected_route_goals=route_added, # legacy metric: selected route additions
                         compact_capacity=compact_capacity, **coverage)
        except Exception as error:
            # Preserve the old route-only behavior if joint encoding/decoding fails.
            clauses = rank_clauses(ranker,instruction,query,nodes,passages,gap=log["gap"],
                                   strategy=log["strategy"]) if capacity else []
            additions = supplement_ids(clauses,original,max(0,min(capacity,BLINK_MAX_ADDITIONS,
                            BLINK_TARGET_ACTIONS-len(baseline))),previous)
            audit.update(status="error",error=f"{type(error).__name__}: {error}",
                         eligible_goals=0,selected_goals=[],selected_evidence={},
                         protected_route_goals=additions,overflow_goals=[],duplicate_goals_skipped={})
        audit["seconds"] = perf_counter()-started
        # Keep historical log key for old evaluation and comparison tools.
        log["atomic_recall"] = audit
    elif capacity:
        clauses = rank_clauses(ranker,instruction,query,nodes,passages,gap=log["gap"],strategy=log["strategy"])
        additions = supplement_ids(clauses,original,capacity,previous)
    elapsed=perf_counter()-start
    return additions,{**log,"clauses":clauses,"supplement_goals":additions,"score_seconds":elapsed,"seconds":elapsed}
