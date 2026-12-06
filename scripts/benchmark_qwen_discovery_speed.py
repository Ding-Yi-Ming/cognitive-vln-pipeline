"""Measure discovery decode controls on original RGB inputs with local A100 inference."""

import argparse
from pathlib import Path

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

from cognitive_vln.instance_label_worker import InstanceLabelWorker
from cognitive_vln.io import append_jsonl, file_digest, write_json
from cognitive_vln.v3.landmark_mapping import DISCOVERY_PROMPT, parse_discovery, decode_json, validate_discovery
from scripts.qwen_discovery_worker import infer_with_array_stop


def run_case(worker, case, image, token_cap):
    request = {"images": [str(image.resolve())], "prompt": DISCOVERY_PROMPT,
               "enable_thinking": False, "max_new_tokens": token_cap}
    if case == "early_array":
        response = infer_with_array_stop(worker, worker.infer, request)
    else:
        response = worker.infer(request)
    torch.cuda.synchronize()
    categories = None
    error = None
    try:
        categories = (validate_discovery(decode_json(response["text"]))
                      if response.get("reached_token_cap") else parse_discovery(response["text"]))
    except (ValueError, TypeError, KeyError) as exc:
        error = str(exc)
    return {"condition": case, "request": request, "image_sha256": file_digest(image),
            "response": response, "categories": categories, "validation_error": error,
            "array_stopped": "early_stop_reason" in response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast-kernels", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("An A100 GPU is required")
    if bool(is_fast_path_available) != args.fast_kernels:
        raise RuntimeError("Loaded kernel set does not match the benchmark condition")
    args.output.mkdir(parents=True, exist_ok=False)
    worker = InstanceLabelWorker(args.weights)
    write_json(args.output / "metadata.json", {**worker.meta, "fast_kernels": args.fast_kernels})
    warmup = run_case(worker, "warmup", args.rgb / "f00000/left.jpg", 24)
    write_json(args.output / "warmup.json", warmup)
    for view in ("front", "left", "right"):
        image = args.rgb / f"f00000/{view}.jpg"
        for case, cap in (("early_array", 128), ("cap_64", 64)):
            result = run_case(worker, case, image, cap)
            append_jsonl(args.output / "requests.jsonl", result)
            response = result["response"]
            print(view, case, round(response["seconds"], 2), response["output_tokens"],
                  "valid" if result["categories"] is not None else "invalid", flush=True)


if __name__ == "__main__":
    main()
