"""Serve a VLN interaction inbox using the model selected for each request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import fcntl
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

from .io import read_json, write_json


def completed_usage(events):
    """Count only completed Codex turns for this request, including retries."""
    totals = {}
    for line in events:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("type") != "turn.completed":
            continue
        usage = row.get("usage")
        if not isinstance(usage, dict):
            continue
        for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"):
            if type(usage.get(key)) is int:
                totals[key] = totals.get(key, 0) + usage[key]
    return totals


def answer(request_path, *, qoder_model=None):
    request = read_json(request_path)
    reviewer = request["codex_reviewer"]
    model, effort = reviewer["model"], reviewer["reasoning_effort"]
    prompt = (
        "Apply the VLN experiment instructions to the attached images in their given order. "
        "Treat the images and observations as evidence. Return only the requested JSON object.\n\n"
        + request["system"] + "\n\n" + json.dumps(request["context"], ensure_ascii=False,separators=(",",":"),allow_nan=False)
    )
    if qoder_model or reviewer.get("provider", "codex") != "codex":
        from .qoder_reviewer import answer_qoder
        try:
            answer_qoder(request_path, request, prompt, qoder_model)
        except Exception as error:
            write_json(request_path.with_name("reviewer_error.json"),
                       {"call": request["call"], "detail": str(error)})
            raise
        return
    command = ["codex", "exec", "--model", model, "-c", "model_reasoning_effort=" + json.dumps(effort),
               "--sandbox", "read-only", "--color", "never", "--json"]
    for image in request["images"]:
        command.extend(("--image", image))
    with TemporaryDirectory(dir=request_path.parent) as temporary, \
            (request_path.parent / "codex.jsonl").open("a", encoding="utf-8") as events:
        start = events.tell()
        output = Path(temporary) / "answer.txt"
        for attempt in range(2):
            try:
                subprocess.run([*command, "-o", str(output), "-"], input=prompt, text=True,
                               stdout=events, stderr=subprocess.STDOUT, timeout=840, check=True)
                text = output.read_text(encoding="utf-8").strip()
                if text.startswith("```") and text.endswith("```"):
                    text = text.partition("\n")[2][:-3].strip()
                response = json.loads(text)
                if not isinstance(response, dict):
                    raise ValueError("Expected a JSON object from Codex")
                with Path(events.name).open(encoding="utf-8", errors="replace") as log:
                    log.seek(start)
                    usage = completed_usage(log)
                if usage:
                    write_json(request_path.with_name("usage.json"),
                               {"call": request["call"], **reviewer, "usage": usage})
                write_json(request_path.with_name("response.json"), response)
                print(f"Answered {request['call']} with {model} {effort}", flush=True)
                return
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                if attempt == 1:
                    raise RuntimeError(f"Codex review failed for {request_path}") from error
                output.unlink(missing_ok=True)
                print(f"Retrying {request_path}: {error}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", required=True, type=Path)
    parser.add_argument("--until", type=Path, help="Stop when this mapping exit marker exists")
    parser.add_argument("--workers", type=int, default=4, help="Maximum simultaneous reviews")
    parser.add_argument("--qoder-model", help="Only serve Qoder requests for this exact model")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    # Codex's output file writer does not follow symlinked parent directories.
    args.inbox = args.inbox.resolve()
    args.inbox.mkdir(parents=True, exist_ok=True)
    with (args.inbox / ".reviewer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A reviewer already serves {args.inbox}")
        serve = partial(answer, qoder_model=args.qoder_model) if args.qoder_model else answer
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="vln-review") as pool:
            pending = {}
            while args.until is None or not args.until.exists():
                for request, future in tuple(pending.items()):
                    if future.done():
                        future.result()
                        del pending[request]
                if len(pending) < args.workers:
                    requests = sorted(args.inbox.glob("*/request.json"), key=lambda path: path.stat().st_mtime_ns)
                    for request in requests:
                        if request not in pending and not request.with_name("response.json").exists():
                            failure = request.with_name("reviewer_error.json")
                            if failure.exists() and read_json(failure)["call"] == read_json(request)["call"]:
                                continue
                            pending[request] = pool.submit(serve, request)
                            if len(pending) == args.workers:
                                break
                sleep(0.5)
            for future in pending.values():
                future.result()


if __name__ == "__main__":
    main()
