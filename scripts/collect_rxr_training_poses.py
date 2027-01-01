"""Read the official English RxR train guide poses, retaining viewpoint intervals only.

Requires RxR_VLNCE_v0/train/train_guide.json.gz, the existing verified training
labels, and https://storage.googleapis.com/rxr-data/rxr_train_guide.jsonl.gz .
The speaker pose is an observation, not an endpoint or an action label.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
import gzip
import json
import random
import threading
import time

import numpy as np
import requests

BASE = "https://storage.googleapis.com/rxr-data/pose_traces/rxr_train/"
THREAD = threading.local()


def guide_roster(labels, train, guides):
    accepted = {key: (p.stem, r["trajectory"], r["text"])
                for p in labels.glob("*.json") for key, r in json.loads(p.read_bytes()).items()
                if r["source"] == "rxr"}
    ids = {}
    with gzip.open(train) as raw:
        for ep in json.load(raw)["episodes"]:
            key = "rxr/" + str(ep["episode_id"])
            if key not in accepted:
                continue
            ins = ep["instruction"]
            source_id = int(ins["instruction_id"])
            if (ins["language"] not in ("en-IN", "en-US") or ep["info"]["role"] != "guide"
                    or accepted[key] != (Path(ep["scene_id"]).stem, str(ep["trajectory_id"]),
                                         ins["instruction_text"]) or source_id in ids):
                raise ValueError("Pose request mismatched the verified English training split")
            ids[source_id] = key
    if len(ids) != len(accepted) or set(ids.values()) != set(accepted):
        raise ValueError("Incomplete English training roster")
    selected = []
    with gzip.open(guides) as stream:
        for raw in map(json.loads, stream):
            i = int(raw["instruction_id"])
            if i not in ids:
                continue
            key = ids.pop(i)
            if (raw["split"] != "train" or raw["language"] not in ("en-IN", "en-US")
                    or accepted[key] != (raw["scan"], str(raw["path_id"]), raw["instruction"])):
                raise ValueError("RxR guide mismatch")
            if len(raw["path"]) >= 3 and raw["timed_instruction"]:
                selected.append((i, key, raw["scan"], raw["path"]))
    if ids or not selected:
        raise ValueError("Missing official guide annotations")
    random.Random(173).shuffle(selected)
    return selected


def intervals(times, panos, path):
    if (times.ndim != 1 or times.shape != panos.shape or not len(times)
            or not np.isfinite(times).all() or (np.diff(times) < 0).any()):
        raise ValueError("Invalid pose clock")
    boundaries = np.r_[0, np.flatnonzero(panos[:-1] != panos[1:]) + 1, len(times)]
    if panos[boundaries[:-1]].tolist() != path:
        raise ValueError("Pose sequence differs from the guide path")
    return [[float(times[i]), float(times[j - 1])] for i, j in zip(boundaries[:-1], boundaries[1:])]


def listeners(rows, followers):
    """Independent executions on the same train IDs. Keep only faithful followers."""
    approved = {job[0]: job for job in rows}
    selected = {}
    seen = set()
    with gzip.open(followers) as stream:
        for row in map(json.loads, stream):
            i = row["instruction_id"]
            if i not in approved:
                continue
            if i in seen:
                raise ValueError("Non-unique follower assignment")
            seen.add(i)
            guide = approved[i][3]
            if (row["metrics"]["sdtw"] >= .8 and len(row["path"]) >= 3
                    and row["path"][0] == guide[0] and len(set(guide) & set(row["path"])) >= 3):
                selected[i] = (row["demonstration_id"], row["path"])
    if seen != approved.keys() or not selected:
        raise ValueError("Incomplete training listener roster")
    return selected


def fetch(job, *, hearing=None):
    i, key, scene, path = job
    if not hasattr(THREAD, "client"):
        THREAD.client = requests.Session()
    record = dict(guide=i, id=key, scene=scene)
    endpoint = f"{i:06}_guide"
    clock = "time"
    if hearing is not None:
        demonstration, path = hearing[i]
        endpoint = f"{demonstration:06}_follower"
        clock = "audio_time"
        record.update(listener=demonstration, panos=path)
    for attempt in range(3):
        try:
            response = THREAD.client.get(BASE + endpoint + "_pose_trace.npz", timeout=(8, 30))
            if response.status_code == 404:
                return dict(record, error="missing_pose")
            response.raise_for_status()
            with np.load(BytesIO(response.content), allow_pickle=False) as f:
                poses = intervals(f[clock], f["pano"], path)
            return dict(record, poses=poses)
        except requests.RequestException as exc:
            if attempt == 2:
                return dict(record, error="request_failed", reason=type(exc).__name__)
            time.sleep(2 ** attempt)
        except (ValueError, KeyError) as exc:
            return dict(record, error="unaligned", reason=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("labels", "train", "guides", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--followers", type=Path,
                        help="Use rxr_train_follower.jsonl.gz and the listener playback clock")
    args = parser.parse_args()
    rows = guide_roster(args.labels, args.train, args.guides)
    hearing = None
    if args.followers:
        hearing = listeners(rows, args.followers)
        rows = [job for job in rows if job[0] in hearing]
    if args.limit:
        rows = rows[:args.limit]
    accepted = {r[1]: r for r in rows}
    if len(rows) != len(accepted):
        raise ValueError("Duplicate guide requests")
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / "poses.jsonl"
    seen = set()
    counts = Counter()
    if dest.exists():
        with dest.open() as f:
            for x in map(json.loads, f):
                job = accepted[x["id"]]
                expected = job[3]
                if hearing is not None:
                    listener, expected = hearing[job[0]]
                    if x.get("listener") != listener or x.get("panos") != expected:
                        raise ValueError("Mismatched cached listener")
                elif "listener" in x:
                    raise ValueError("Cannot reuse listener times as guide times")
                if (x["id"] in seen or x["guide"] != job[0] or x["scene"] != job[2]
                        or ("poses" in x and len(x["poses"]) != len(expected))):
                    raise ValueError("Unexpected cached training pose")
                seen.add(x["id"])
                counts[x.get("error", "ok")] += 1
    print("English training guides", len(rows), "cached", len(seen), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, dest.open("a") as fp:
        remaining = [r for r in rows if r[1] not in seen]
        for i in range(0, len(remaining), 128):
            if (args.out / "user-paused.json").exists():
                raise SystemExit(75)
            for row in pool.map(partial(fetch, hearing=hearing), remaining[i:i+128]):
                counts[row.get("error", "ok")] += 1
                print(json.dumps(row, separators=(",", ":")), file=fp)
            fp.flush()
            print(counts.total(), dict(counts), flush=True)
            if counts["request_failed"] > max(20, counts.total() // 10):
                raise ValueError("Official guide trace requests are failing")
    if counts.total() != len(rows) or not counts["ok"]:
        raise ValueError("No verified guide poses")
    (args.out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
