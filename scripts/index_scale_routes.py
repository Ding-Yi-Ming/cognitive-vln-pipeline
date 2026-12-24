"""Index only the original ScaleVLN training augmentation on verified HM3DSem train assets."""

import argparse
import codecs
import csv
import io
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from prepare_hm3dsem_geometry import official

from cognitive_vln.map_policy.config import read, write

SOURCE = "OpenGVLab/ScaleVLN@8ef638db28d49184e23ad3edf8aa5281fd8db7e3"
TRAIN = "r2r_preprocess_data/annotations/R2R_scalevln_ft_aug_enc.json"


def records(f):
    # Incremental JSON reading avoids expanding the entire augmentation in RAM.
    utf = codecs.getincrementaldecoder("utf-8")()
    dec = json.JSONDecoder()
    rest = ""
    first = True
    while True:
        block = f.read(2**20)
        buf = rest + utf.decode(block, final=not block)
        if first:
            if not buf.startswith("["):
                raise ValueError("Expected a JSON array")
            first = False
            buf = buf[1:]
        i = 0
        while True:
            while i < len(buf) and buf[i] in " \r\n\t,":
                i += 1
            if i >= len(buf) or buf[i] == "]":
                break
            try:
                entry, i = dec.raw_decode(buf, i)
            except json.JSONDecodeError:
                if not block:
                    raise
                break
            yield entry
        rest = buf[i:]
        if not block:
            break
        if len(rest) >= 2**20:
            raise ValueError("Malformed or oversized episode")
    if rest.strip() != "]":
        raise ValueError("Truncated augmentation")


def index(c, root, archive, labels, boxes, meshes):
    split = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    excluded = {s for group in split.values() for s in group}
    instances = official(labels)
    geometry = read(boxes)["scenes"]
    rooms = {s: {} for s in geometry}
    with ZipFile(labels / "statistics/HM3DSem-v0.2.zip") as z:
        for row in csv.reader(
            io.TextIOWrapper(
                z.open("Per_Scene_Region_Weighted_Votes.csv"), encoding="utf-8-sig"
            )
        ):
            if row and row[0] in rooms:
                vote = row[-1].strip().lower()
                if (
                    vote
                    and vote not in ("unknown room", "hall/stairwell")
                    and not vote.startswith("tie")
                ):
                    rooms[row[0]][int(row[1])] = vote
    counts = Counter()
    with ZipFile(archive) as z, ExitStack() as files:
        targets = {}
        for s, g in sorted(geometry.items()):
            if (
                not re.fullmatch(r"[0-9]{5}-[a-zA-Z0-9]+", s)
                or s not in instances
                or s in excluded
                or s[6:] in excluded
                or int(s[:5]) >= 800
            ):
                raise ValueError(f"Not a unique training building {s}")
            mesh = (meshes / s / (s[6:] + ".basis.navmesh")).resolve(strict=True)
            if (
                len(instances[s]) != g["instances"]
                or not set(map(int, g["boxes"])) <= instances[s].keys()
            ):
                raise ValueError("Unmatched semantic annotation")
            folder = root / s
            folder.mkdir(exist_ok=True)
            write(
                folder / "map.json",
                {
                    "scene": s,
                    "mesh": str(mesh),
                    "connectivity": json.load(
                        z.open(
                            f"r2r_preprocess_data/connectivity/{s}_connectivity.json"
                        )
                    ),
                    "boxes": g["boxes"],
                    "floor_support": [g["floor_hits"], g["points"]],
                    "rooms": rooms[s],
                    "labels": instances[s],
                },
            )
            targets[s] = files.enter_context((folder / "episodes.jsonl").open("w"))
        total = 0
        with z.open(TRAIN) as src:
            for row in records(src):
                total += 1
                s = row["scan"]
                if s not in targets:
                    continue
                (text,) = row["instructions"]
                path = row["path"]
                if not math.isfinite(row["heading"]) or len(path) < 2 or not text:
                    raise ValueError("Missing demonstration")
                targets[s].write(
                    json.dumps([path, row["heading"], text], separators=(",", ":"))
                    + "\n"
                )
                counts[s] += 1
    if set(counts) != set(geometry) or not counts:
        raise ValueError("Missing training scene")
    write(
        root / "index.json",
        {
            "source": SOURCE,
            "file": TRAIN,
            "entries": total,
            "matched": sum(counts.values()),
            "scenes": counts,
        },
    )
    print(total, sum(counts.values()), len(counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "out", "archive", "labels", "boxes", "meshes"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index(
        read(args.config), args.out, args.archive, args.labels, args.boxes, args.meshes
    )
