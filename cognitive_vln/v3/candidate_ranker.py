"""Optional zero-shot candidate proposal via a tiny CPU cross-encoder.

Only ranks real, checked routes. No model-generated node IDs, reference paths,
RGB, stop/replan decisions or mapping changes enter this module.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import erf

from ..io import file_digest
from .evidence_trust import object_trust

MODEL_ID = "cross-encoder/ettin-reranker-17m-v1"
REVISION = "9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6"
FILES = ("onnx/model_quint8_avx2.onnx", "tokenizer.json",
         "2_Dense/model.safetensors", "3_LayerNorm/model.safetensors", "4_Dense/model.safetensors")
PROTOCOL = "ettin17m_cpu_path_ranking_v1"


class EttinRanker:
    """Official quantized encoder plus its original pretrained classification head.

    The ONNX file exports the backbone, not the CrossEncoder's final score.
    Reproduce its CLS pooling, Dense/GELU, LayerNorm and Dense/identity modules.
    """
    def __init__(self, directory, *, max_length=384, batch_size=16, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from safetensors.numpy import load_file

        root = Path(directory)
        paths = [root / name for name in FILES]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing ranker file {path}; run scripts/download_candidate_ranker.py")
        self.meta = {"protocol": PROTOCOL, "model": MODEL_ID, "revision": REVISION,
                     "max_length": max_length, "batch_size": batch_size, "threads": threads,
                     "files_sha256": {name: file_digest(path) for name, path in zip(FILES, paths)}}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(paths[0]), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(paths[1]))
        self.tokenizer.enable_truncation(max_length=max_length, strategy="longest_first")
        self.tokenizer.enable_padding(pad_id=50283, pad_token="[PAD]")
        self.dense, self.norm, self.head = [load_file(p) for p in paths[2:]]
        self.batch_size = batch_size

    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), self.batch_size):
            batch = self.tokenizer.encode_batch([(query, doc) for doc in passages[i:i+self.batch_size]])
            inputs = {"input_ids": np.asarray([b.ids for b in batch], dtype=np.int64),
                      "attention_mask": np.asarray([b.attention_mask for b in batch], dtype=np.int64)}
            cls = self.session.run(["last_hidden_state"], inputs)[0][:, 0, :]
            x = cls @ self.dense["linear.weight"].T
            x = x * .5 * (1 + erf(x / np.float32(np.sqrt(2))))
            x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
            x = x * self.norm["norm.weight"] + self.norm["norm.bias"]
            scores.extend((x @ self.head["linear.weight"].T + self.head["linear.bias"]).ravel().tolist())
        return scores


def _join(items):
    return ", ".join(dict.fromkeys(str(x) for x in items if x)) or "unknown"


def event_text(event):
    kind, label = event.get("type"), event.get("label", "")
    if kind == "enter_region":
        return f"enter {label}"
    if kind == "turn":
        return f"turn {label}"
    if kind == "elevation_transition":
        return label
    if kind == "cross_portal":
        return f"cross {label}"
    if kind == "approach_landmark":
        return f"approach {label}"
    if kind == "pass_landmark":
        return f"pass {label}" + (f" on the {event['side']}" if event.get("side") else "")
    return f"see {label}"


def _trusted_events(planner, events):
    return [event_text(e) for e in events if not e.get("entity") or (
        e["entity"] in planner.entities and object_trust(planner.entities[e["entity"]]) in {"verified", "reliable"})]


def query_text(planner, instruction, current, history):
    region_names = lambda ids: _join(planner.regions[r]["label"] for r in ids if r in planner.regions)
    where = region_names(planner.nodes[current]["regions"]) if current in planner.nodes else "unknown"
    context = []
    for row in history.get("movements", [])[-4:]:
        if row.get("moved_m", 0) <= .02:
            continue
        context.append(_join(_trusted_events(planner, row.get("events", []))) +
                       f"; regions: {region_names(row.get('regions', []))}")
    return (f"Navigation instruction: {instruction.strip()} Current region: {where}. "
            f"Already travelled: {'; '.join(context) if context else 'start of instruction'}.")


def passage_text(planner, option):
    region_names = _join(planner.regions[r]["label"] for r in option["regions"] if r in planner.regions)
    targets = _join(t["name"] for t in option["destination"].get("targets", [])
                    if t.get("semantic_confidence") in {"verified", "reliable"})
    # Repeated detections of identical semantic events are not extra evidence.
    events = "; ".join(dict.fromkeys(_trusted_events(planner, option["evidence"]))) or "no mapped landmark events"
    return (f"Start moving {option['direction']}, travel {option['distance_m']:.1f} meters. "
            f"Destination region: {region_names}. Destination landmarks: {targets}. "
            f"Route in order: {events}.")


def select_candidates(ranker, planner, current, instruction, history, options, previous_options, max_moves):
    """Rank the entire verified pool before truncation; no heading quota or lexical scores."""
    start = perf_counter()
    query = query_text(planner, instruction, current, history)
    passages = [passage_text(planner, option) for option in options]
    scores = np.asarray(ranker.score(query, passages), dtype=float)
    if scores.shape != (len(options),) or not np.isfinite(scores).all():
        raise ValueError("candidate ranker yielded missing or non-finite scores")
    order = sorted(range(len(options)), key=lambda i: (-scores[i], options[i]["goal"]))
    # REPLAN should actually expose new alternatives, but preserve a valid
    # old choice if there are too few new checked paths.
    order.sort(key=lambda i: options[i]["goal"] in previous_options)
    selected = order[:max_moves]
    log = {"protocol": PROTOCOL, "query": query, "pool_size": len(options),
           "seconds": perf_counter()-start,
           "ranking": [{"goal": options[i]["goal"], "score": float(scores[i]),
                        "selected": i in selected, "description": passages[i]} for i in order]}
    return [options[i] for i in selected], log
