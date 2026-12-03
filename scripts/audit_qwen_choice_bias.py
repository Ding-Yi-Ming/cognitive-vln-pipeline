"""Replay saved V3 Qwen requests with independent label and display-order changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random

from cognitive_vln.io import append_jsonl, file_digest, read_json, write_json
from cognitive_vln.pipeline.cli import immutable, locked
from cognitive_vln.worker import ModelWorker


MODELS = ("0.8B", "2B")
MODES = ("full", "compact")
FACTORS = ("letter", "order")
TRIALS = 3
SEED = 173


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_source(root):
    cases, fingerprints = {}, {}
    for model in MODELS:
        protocol = read_json(root/model/"protocol.json")
        cases[model] = []
        for mode in MODES:
            for episode in protocol["split"]["evaluation"]:
                path = root/model/mode/"episodes"/f'{episode["id"]}.json'
                row = read_json(path)
                fingerprints[str(path)] = file_digest(path)
                for d in row["decisions"]:
                    scoring = d["scoring"]
                    request = scoring["input"]
                    payload, end = json.JSONDecoder().raw_decode(request["prompt"])
                    if (scoring["rule"] != "raw_logit_argmax" or payload != d["decision_input"]
                            or compact(payload) != request["prompt"][:end]
                            or [r["id"] for r in payload["candidates"]] != request["ids"]):
                        raise ValueError(f"Unexpected request structure in {path}")
                    key = f'{model}/{mode}/{episode["id"]}/{d["index"]}'
                    cases[model].append({"key": key, "model": model, "mode": mode, "episode": episode["id"],
                                         "index": d["index"], "request": request, "payload": payload,
                                         "suffix": request["prompt"][end:], "original_winner": d["selected_id"],
                                         "original_logits": scoring["scores"]})
    if sum(len(group) for group in cases.values()) != 332:
        raise ValueError("Expected all 332 archived Qwen decisions")
    return cases, fingerprints


def displaced_slots(n, seed):
    order = list(range(n))
    Random(seed).shuffle(order)
    for rotation in range(1, 1+min(TRIALS, n-1)):
        permutation = [None]*n
        for index, old in enumerate(order):
            permutation[old] = order[(index+rotation) % n]
        yield permutation


def design(case):
    saved = case["request"]
    payload = case["payload"]
    rows = payload["candidates"]
    original = [r["id"] for r in rows]
    yield "original", 0, saved, original, original
    for factor in FACTORS:
        seed = int(sha256(f'{SEED}:{case["key"]}:{factor}'.encode()).hexdigest(), 16)
        for trial, permutation in enumerate(displaced_slots(len(rows), seed), 1):
            if factor == "letter":
                changed = [{**row, "id": original[permutation[i]]} for i, row in enumerate(rows)]
                target_by_position = original
            else:
                changed = [rows[i] for i in permutation]
                target_by_position = [r["id"] for r in changed]
            new_payload = {**payload, "candidates": changed}
            displayed = [row["id"] for row in changed]
            originals_by_id = {r["id"]: r for r in rows}
            if (set(displayed) != set(original)
                    or not all({**r, "id": target} == originals_by_id[target]
                               for r, target in zip(changed, target_by_position))
                    or (factor == "letter" and not all(a!=b for a, b in zip(original, displayed)))
                    or (factor == "order" and not all(a!=b for a, b in zip(original, target_by_position)))):
                raise ValueError(f'Invalid counterfactual for {case["key"]}')
            # Keep the selectable token order constant outside the prompt, including its tie-break behavior.
            request = {**saved, "prompt": compact(new_payload)+case["suffix"]}
            yield factor, trial, request, displayed, target_by_position


def replay_one(worker, case):
    observations = []
    for factor, trial, request, display, targets in design(case):
        output = worker.call(request)
        logits = output["scores"]
        order = request["ids"]
        if set(order) != set(logits) or not all(map(isfinite, logits.values())):
            raise ValueError(f'Invalid model response for {case["key"]}')
        best = max(order, key=logits.__getitem__)
        position = display.index(best)
        tied = [label for label in order if logits[label] == logits[best]]
        observations.append({"factor": factor, "trial": trial, "request": request,
                             "display_letters": display, "display_original_targets": targets,
                             "winner_letter": best, "winner_target": targets[position],
                             "winner_position": position+1, "top_tied_letters": tied,
                             "scoring": output})
    return {k:v for k,v in case.items() if k not in {"request", "payload", "suffix"}} | {
        "candidates": case["payload"]["candidates"], "replays": observations}


def replay_model(model, cases, source, out):
    model_dir = source/model
    protocol = read_json(model_dir/"protocol.json")
    student = protocol["settings"]["student"]
    archived = read_json(model_dir/"model.json")
    journal = out/f"{model}.jsonl"
    with locked(out/model):
        complete = set()
        calls = 0
        if journal.is_file():
            with journal.open(encoding="utf-8") as source_log:
                for line in source_log:
                    result = json.loads(line)
                    complete.add(result["key"])
                    calls += len(result["replays"])
        if not complete.issubset(row["key"] for row in cases):
            raise ValueError(f"Unknown recorded case for {model}")
        if len(complete) < len(cases):
            with ModelWorker(student["model_python"], "qwen-rank", student["weights"],
                             out/model/"worker.log", timeout=180) as worker:
                if worker.meta["file_hashes"] != archived["file_hashes"]:
                    raise ValueError(f"Weights differ from archived {model}")
                write_json(out/model/"model.json", worker.meta)
                for case in cases:
                    if case["key"] in complete:
                        continue
                    result = replay_one(worker, case)
                    append_jsonl(journal, result)
                    complete.add(case["key"])
                    calls += len(result["replays"])
                    if len(complete) % 10 == 0 or len(complete) == len(cases):
                        print(f"{model}: {len(complete)}/{len(cases)} requests, {calls} forwards", flush=True)
        write_json(out/model/"complete.json", {"cases": len(complete), "forwards": calls})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/v3-qwen-only"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, files = load_source(args.source)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    immutable(out/"protocol.json", {"seed": SEED, "max_trials_per_factor": TRIALS, "source_files": files,
                                    "cases": {k:len(v) for k,v in cases.items()},
                                    "script_sha256": file_digest(__file__)})
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        jobs = [pool.submit(replay_model, model, cases[model], args.source, out) for model in MODELS]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
