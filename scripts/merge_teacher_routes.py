"""Combine independently verified, nonoverlapping RxR train shards for T1."""

import argparse
import pickle
from pathlib import Path

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.replay import dump


def merge(sources, out, train):
    manifests = [read(src / "verified.json") for src in sources]
    result = {key: manifests[0][key] for key in ("seed", "parts", "segment_steps")}
    if any(any(m[k] != v for k, v in result.items()) for m in manifests):
        raise ValueError("Different training plans")
    out.mkdir(exist_ok=False, parents=True)
    scenes = {}
    seen = set()
    for scene in sorted(set().union(*(m["scenes"] for m in manifests))):
        if scene not in train:
            raise ValueError("Unexpected training building")
        shards = [
            {"ids": [], "states": 0, "segments": 0} for _ in range(result["parts"])
        ]
        rows = []
        for src, manifest in zip(sources, manifests, strict=True):
            if scene not in manifest["scenes"]:
                continue
            with (src / f"{scene}.pkl").open("rb") as f:
                examples = pickle.load(f)
            lookup = {key: len(trace["samples"]) for key, _, trace, _ in examples}
            found = set()
            for chunk, part in zip(shards, manifest["scenes"][scene], strict=True):
                size = result["segment_steps"]
                if part["states"] != sum(lookup[k] for k in part["ids"]) or part[
                    "segments"
                ] != sum((lookup[k] + size - 1) // size for k in part["ids"]):
                    raise ValueError("Changed RxR supervision")
                for key in part["ids"]:
                    if key in seen or not key.startswith("rxr/"):
                        raise ValueError("Duplicated or invalid RxR instruction")
                    seen.add(key)
                    found.add(key)
                for name in chunk:
                    chunk[name] += part[name]
            if found != lookup.keys() or len(examples) != len(found):
                raise ValueError("Unverified or missing training data")
            rows.extend(examples)
        scenes[scene] = shards
        dump(out / f"{scene}.pkl", rows)
    result["scenes"] = scenes
    for key in ("routes", "states", "stop", "corrections", "optional_stop", "neutral"):
        result[key] = sum(m[key] for m in manifests)
    if (
        not seen
        or len(seen) != result["routes"]
        or result["states"]
        != sum(p["states"] for group in scenes.values() for p in group)
    ):
        raise ValueError("Wrong totals")
    write(out / "verified.json", result)
    print(len(scenes), result["routes"], result["states"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    a = parser.parse_args()
    splits = read(a.split)
    merge(
        a.sources,
        a.out,
        set(splits["train"]) - set(splits["val_unseen"] + splits["test"]),
    )
