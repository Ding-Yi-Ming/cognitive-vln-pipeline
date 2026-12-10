"""Serve a VLN interaction inbox using the model selected for each request."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep

from .io import read_json, write_json


def answer(request_path):
    request = read_json(request_path)
    reviewer = request["codex_reviewer"]
    model, effort = reviewer["model"], reviewer["reasoning_effort"]
    prompt = (
        "Apply the VLN experiment instructions to the attached images in their given order. "
        "Treat the images and observations as evidence. Return only the requested JSON object.\n\n"
        + request["system"] + "\n\n" + json.dumps(request["context"], ensure_ascii=False)
    )
    command = ["codex", "exec", "--model", model, "-c", "model_reasoning_effort=" + json.dumps(effort),
               "--sandbox", "read-only", "--color", "never", "--json"]
    for image in request["images"]:
        command.extend(("--image", image))
    with TemporaryDirectory(dir=request_path.parent) as temporary, \
            (request_path.parent / "codex.jsonl").open("a", encoding="utf-8") as events:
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
    args = parser.parse_args()
    args.inbox.mkdir(parents=True, exist_ok=True)
    with (args.inbox / ".reviewer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A reviewer already serves {args.inbox}")
        while args.until is None or not args.until.exists():
            for request in sorted(args.inbox.glob("*/request.json"), key=lambda path: path.stat().st_mtime_ns):
                if not request.with_name("response.json").exists():
                    answer(request)
            sleep(0.5)


if __name__ == "__main__":
    main()
