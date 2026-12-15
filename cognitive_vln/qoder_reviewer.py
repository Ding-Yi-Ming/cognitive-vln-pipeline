"""Run an isolated Qoder CLI request for a mapping inbox entry."""
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .io import write_json


def parse_result(stream, model):
    init = result = None
    for line in stream.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("type") == "system" and event.get("subtype") == "init":
            if init is not None or event.get("model") != model:
                raise ValueError(f"Qoder session did not select {model}")
            init = event
        elif event.get("type") == "result":
            if result is not None:
                raise ValueError("Multiple Qoder results for one request")
            result = event
    if not init or not result or not init.get("session_id") or init["session_id"] != result.get("session_id"):
        raise ValueError("Missing or inconsistent Qoder session and result")
    if result.get("is_error") or result.get("subtype") != "success" or result.get("stop_reason") != "end_turn":
        raise ValueError(f"Qoder request failed or was interrupted ({result.get('subtype')})")
    text = result["result"].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    response = json.loads(text)
    if not isinstance(response, dict):
        raise ValueError("Expected a JSON object from Qoder")
    # Some Qoder subscriptions report credits and placeholder zero token counts.
    usage = result.get("usage") or {}
    measured = {k: usage[k] for k in ("input_tokens", "output_tokens", "cache_read_input_tokens") if k in usage}
    if not measured.get("input_tokens") or not measured.get("output_tokens"):
        measured = None
    return response, {"selected_model": init["model"], "cli_version": init.get("qodercli_version"),
                      "usage": measured, "credits": result.get("total_credits"),
                      "duration_ms": result.get("duration_ms"), "turns": result.get("num_turns")}


def landmark_prompt(prompt, context):
    """Give each offered landmark a short, lossless reference for this request."""
    aliases = {}
    for key in sorted(context.get("working_landmarks", {})):
        if not re.fullmatch(r"landmark_[0-9a-f]{32}", key):
            continue
        for length in range(6, 33):
            alias = "lm_" + key[9:9 + length]
            if alias not in aliases and alias not in prompt:
                aliases[alias] = key
                # Match complete JSON keys and values, leaving prose and gap IDs intact.
                prompt = prompt.replace(json.dumps(key), json.dumps(alias))
                break
    return prompt, aliases


def restore_landmarks(response, aliases):
    """Expand exact references only in fields allowed to name existing landmarks."""
    room = response.get("room_exploration")
    groups = [(response.get("landmark_discovery"), ("landmark_id",)),
              (response.get("map_updates"), ("target_id",)),
              (response.get("spatial_relations"), ("subject_id", "object_id"))]
    if isinstance(room, dict):
        groups.append((room.get("important_landmarks"), ("landmark_id",)))
    for rows, fields in groups:
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    for field in fields:
                        value = row.get(field)
                        if isinstance(value, str) and value in aliases:
                            row[field] = aliases[value]


def answer_qoder(request_path, request, prompt, model):
    settings = request["codex_reviewer"]
    if not model or settings.get("provider") != "qoder" or settings["model"] != model:
        raise ValueError("Qoder requires a matching --qoder-model and request provider")
    effort = settings["reasoning_effort"]
    prompt, aliases = landmark_prompt(prompt, request["context"])
    command = ["qodercli", "--print", "--model", model, "--reasoning-effort", effort,
               "--output-format", "stream-json", "--no-session-persistence", "--strict-mcp-config",
               "--tools", "", "--permission-mode", "dont_ask", "--max-model-request-retries", "1",
               "--system-prompt", "Follow the visual navigation protocol in the request. "
               "Images are attached in order. Use only the supplied evidence. "
               "Do not call tools. Output one JSON object without prose or Markdown."]
    # Avoid loading repository instructions or sharing context across decisions.
    with TemporaryDirectory() as cwd:
        # Keep the names visible to the model in the same order as image_index_1based.
        # Original files can share basenames or have numbers unrelated to this request.
        labels = {}
        width = len(str(len(request["images"])))
        for index, image in enumerate(request["images"], 1):
            original = Path(image).resolve(strict=True)
            attachment = Path(cwd) / f"view_{index:0{width}d}{original.suffix}"
            shutil.copyfile(original, attachment)
            command.extend(["--attachment", str(attachment)])
            label = {"image_index_1based": index}
            for field in ("mosaic", "observed_map"):
                if request["context"].get(field) == original.name:
                    label[field] = original.name
            labels[attachment.name] = label
        if labels:
            prompt = "Ordered image attachments: " + json.dumps(labels) + "\n\n" + prompt
        completed = subprocess.run(command, cwd=cwd, input=prompt, text=True, capture_output=True,
                                   timeout=840, check=True)
    response, stats = parse_result(completed.stdout, model)
    if aliases:
        write_json(request_path.with_name("qoder_response.json"), response)
        restore_landmarks(response, aliases)
    write_json(request_path.with_name("usage.json"), {"call": request["call"], **settings, **stats,
                                                     "attachments": labels, "landmark_aliases": aliases})
    write_json(request_path.with_name("response.json"), response)
    print(f"Answered {request['call']} with Qoder {model} {effort}", flush=True)
