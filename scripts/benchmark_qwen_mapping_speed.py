"""Profile saved mapping requests or replay them on CUDA with identical evidence.

Compare fast-kernel OFF/ON using the same weights, request archive and subset.
No changes to production thresholds, prompts, image sizes, or GPT review policy.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from cognitive_vln.io import digest, file_digest, write_json, append_jsonl
from cognitive_vln.v3.landmark_mapping import (
    decode_json, parse_discovery, validate_discovery, validate_compact_batch,
)

STAGES = {"discovery": "qwen-discovery-requests.jsonl", "review": "quality/qwen-review-requests.jsonl"}


def read_requests(root, stage, limit=None):
    path = root / STAGES[stage]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Evenly span the full archive instead of preferentially choosing short calls.
    if limit and limit < len(rows):
        indices = [i * (len(rows) - 1) // max(1, limit - 1) for i in range(limit)]
    else:
        indices = range(len(rows))
    for index in indices:
        row = rows[index]
        images = [root / name for name in row["images"]]
        if not images or len(images) != len(row["image_sha256"]):
            raise ValueError(f"missing image digests: {stage}/{index}")
        for image, sha in zip(images, row["image_sha256"]):
            if file_digest(image) != sha:
                raise ValueError(f"changed image evidence: {image}")
        request = {**row["request"], "images": [str(image.resolve()) for image in images]}
        yield {"stage": stage, "index": index, "request": request,
               "request_sha256": digest({"request": row["request"], "images": row["image_sha256"]}),
               "recorded": row["response"]}


def normalize(stage, request, response):
    """Production validators; compare semantics, not JSON formatting."""
    try:
        if stage == "discovery":
            names = (validate_discovery(decode_json(response["text"]))
                     if response.get("reached_token_cap") else parse_discovery(response["text"]))
            return {"valid": True, "categories": sorted(names)}
        # Mapping requests end with the serialized candidate context (possibly
        # followed by a retry instruction). It is the authority for allowed IDs/refs.
        context_text = request["prompt"].rsplit("\n{", 1)[1]
        context, _ = json.JSONDecoder().raw_decode("{" + context_text)
        refs = {eid: entry["allowed_refs"] for eid, entry in context.items()}
        accepted, errors = validate_compact_batch(decode_json(response["text"]), refs)
        return {"valid": not errors, "records": {eid: {key: row[key] for key in
                ("category", "object_type", "issues", "suspect_refs")} for eid, row in accepted.items()},
                "invalid_ids": sorted(errors)}
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return {"valid": False, "error": str(error)}


def summary(rows, field):
    result = {}
    for stage in STAGES:
        subset = [row for row in rows if row["stage"] == stage]
        if not subset:
            continue
        responses = [row[field] for row in subset]
        secs = [r["seconds"] for r in responses]
        out = {"requests": len(subset), "images": sum(len(row["request"]["images"]) for row in subset),
               "seconds": sum(secs), "median_seconds": median(secs),
               "input_tokens": sum(r.get("input_tokens", 0) for r in responses),
               "output_tokens": sum(r.get("output_tokens", 0) for r in responses),
               "token_cap_hits": sum(bool(r.get("reached_token_cap")) for r in responses),
               "valid_requests": sum(row[field + "_normalized"]["valid"] for row in subset)}
        if field == "replay":
            out["semantic_matches_to_archive"] = sum(row["replay_normalized"] == row["recorded_normalized"] for row in subset)
            out["peak_gpu_mib"] = max(r["peak_gpu_mib"] for r in responses)
        result[stage] = out
    return result


def compare_runs(previous, current):
    """Reject different model weights or changed evidence; compare warm runs."""
    if any(previous["model"].get(k) != current["model"].get(k)
           for k in ("weights", "config_sha256", "device", "dtype", "torch", "transformers")):
        raise ValueError("speed comparison requires identical model weights, config, device and base runtime")
    old = {(r["stage"], r["index"], r["request_sha256"]): r for r in previous["rows"]}
    new = {(r["stage"], r["index"], r["request_sha256"]): r for r in current["rows"]}
    if old.keys() != new.keys() or not new:
        raise ValueError("speed comparison requires exactly the same requests/images")
    result = {}
    for stage in STAGES:
        keys = [k for k in new if k[0] == stage]
        if not keys:
            continue
        a = sum(old[k]["replay"]["seconds"] for k in keys)
        b = sum(new[k]["replay"]["seconds"] for k in keys)
        result[stage] = {"before_seconds": a, "after_seconds": b, "speedup": a / b,
                         "valid_before": sum(old[k]["replay_normalized"]["valid"] for k in keys),
                         "valid_after": sum(new[k]["replay_normalized"]["valid"] for k in keys),
                         "identical_semantic_requests": sum(old[k]["replay_normalized"] == new[k]["replay_normalized"] for k in keys),
                         "requests": len(keys), "changed_requests": [k[1] for k in keys if old[k]["replay_normalized"] != new[k]["replay_normalized"]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="extracted 80-view experiment")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--limit", type=int, help="requests per stage; omit for complete logs")
    parser.add_argument("--profile-only", action="store_true", help="CPU: authenticate images and summarize recorded inference")
    parser.add_argument("--weights", type=Path, help="local model directory for CUDA replay")
    parser.add_argument("--expect-fast-kernels", choices=["on", "off"], help="assert actual Qwen fast-kernel availability before timing")
    parser.add_argument("--compare", type=Path, help="previous CUDA replay summary.json")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.profile_only and (args.weights is None or args.expect_fast_kernels is None):
        parser.error("CUDA replay requires --weights and --expect-fast-kernels")
    if args.profile_only and args.compare:
        parser.error("--compare requires CUDA replay")
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    rows = [row for stage in stages for row in read_requests(args.archive.resolve(), stage, args.limit)]
    if not rows:
        raise ValueError("empty request archive")
    for row in rows:
        row["recorded_normalized"] = normalize(row["stage"], row["request"], row["recorded"])
    result = {"mode": "recorded_profile" if args.profile_only else "cuda_replay", "recorded": summary(rows, "recorded"), "rows": rows}
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.profile_only:
        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available
        from cognitive_vln.instance_label_worker import InstanceLabelWorker
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for actual inference timing")
        if bool(is_fast_path_available) != (args.expect_fast_kernels == "on"):
            raise RuntimeError("Qwen fast-kernel availability does not match the requested condition")
        t = perf_counter()
        worker = InstanceLabelWorker(args.weights)
        result["model"] = {**worker.meta, "fast_kernels": bool(is_fast_path_available), "load_seconds": perf_counter() - t}
        for stage in stages:
            subset = [r for r in rows if r["stage"] == stage]
            if not subset:
                continue
            # Warm the exact stage once; never include model load/warmup in throughput.
            worker.infer(subset[0]["request"])
            torch.cuda.synchronize()
            for row in subset:
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                response = worker.infer(row["request"])
                torch.cuda.synchronize()
                # Include preprocessing, host↔GPU transfer and actual completion.
                response["seconds"] = perf_counter() - start
                response["peak_gpu_mib"] = torch.cuda.max_memory_allocated() / 2**20
                row["replay"] = response
                row["replay_normalized"] = normalize(stage, row["request"], response)
                append_jsonl(args.output / "requests.jsonl", row)
                print(stage, row["index"], round(response["seconds"], 3), row["replay_normalized"]["valid"], flush=True)
        result["replay"] = summary(rows, "replay")
        if args.compare:
            result["comparison"] = compare_runs(json.loads(args.compare.read_text()), result)
    write_json(args.output / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
