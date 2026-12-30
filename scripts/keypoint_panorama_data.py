"""Reconstruct the original training paths of the public Gemini release.

Run under the Habitat interpreter. Decode the text in keypoint_panorama_pool
only after the full ordered sequence has been matched, never by endpoints.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

from keypoint_marky_data import building, held_out_pairs
from keypoint_wait import exit_if_paused


def prepare(base, out):
    out.mkdir()
    (out / "user-paused.json").symlink_to(out.parent / "user-paused.json")
    excluded = held_out_pairs(base)
    paths = defaultdict(set)
    source = Path("data/etp_r1/R2R_Prevalent_gemini_aug_enc_xlmr.jsonl")
    n = 0
    with source.open() as stream:
        for n, line in enumerate(stream, 1):
            if n % 10000 == 0:
                exit_if_paused(out)
            x = json.loads(line)
            if (x["scan"] not in excluded or x["task_type_encoding"] != 3
                    or not x["instr_id"].startswith("Prevalent_gemini_")):
                raise ValueError("Unexpected record or non-training scene")
            paths[x["scan"]].add(tuple(x["path"]))
    counts = {s: len(p) for s, p in paths.items()}
    if (n, len(paths), sum(counts.values())) != (1046280, 60, 175132):
        raise ValueError(f"Wrong training release: {n}, {len(paths)}, {sum(counts.values())}")
    print("Original instructions and panorama paths", n, sum(counts.values()))
    for scene in sorted(counts):
        with (out / (scene + ".raw")).open("x") as f:
            for path in sorted(paths.pop(scene)):
                print(json.dumps(dict(scan=scene, path=path)), file=f)
    tasks = [(s, base, out, *excluded[s]) for s in sorted(counts)]
    totals, scenes = Counter(), {}
    with ProcessPoolExecutor(3) as pool:
        for scene, stats in pool.map(partial(building, panoramas=True), tasks):
            exit_if_paused(out)
            if sum(stats.values()) != counts[scene]:
                raise ValueError("Incomplete path projection")
            totals.update(stats)
            scenes[scene] = stats
            print(scene, stats)
    print("Projected", totals)
    (out / "alignment.json").write_text(json.dumps(dict(input=n, totals=totals, scenes=scenes)))
    for scene in counts:
        (out / (scene + ".raw")).unlink()


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
