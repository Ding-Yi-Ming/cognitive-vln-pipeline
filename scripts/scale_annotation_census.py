"""Account for every record in the ScaleVLN finetuning archive, before selection."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from index_scale_routes import TRAIN, records


def adjacency(rows):
    # Check IDs, not the assumption that numerical IDs equal file positions.
    keys = [r["image_id"] for r in rows]
    if len(keys) != len(set(keys)) or any(len(r["unobstructed"]) != len(keys) for r in rows):
        raise ValueError("Invalid connectivity")
    return {u: frozenset(v for v, ok in zip(keys, r["unobstructed"]) if ok)
            for u, r in zip(keys, rows) if r["included"]}


def check(row, links):
    path = row["path"]
    if len(path) < 2 or not math.isfinite(row["heading"]) or not any(s.strip() for s in row["instructions"]):
        return "invalid"
    if any(p not in links for p in path):
        return "unknown_vertex"
    if any(b not in links[a] for a, b in zip(path, path[1:])):
        return "missing_edge"
    return "linked"


def census(archive, inputs, source, out):
    official = set(json.loads((source/"index.json").read_text())["scenes"])
    nav = {p.parent.name for p in inputs.glob("*/*.basis.navmesh")}
    graphs, counts = {}, defaultdict(Counter)
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("r2r_preprocess_data/connectivity/") and name.endswith("_connectivity.json"):
                key = Path(name).name.removesuffix("_connectivity.json")
                graphs[key] = adjacency(json.loads(z.read(name)))
        print("Graphs", len(graphs), "local geometry", len(nav), "semantic maps", len(official), flush=True)
        with z.open(TRAIN) as f:
            for i, row in enumerate(records(f), 1):
                scene = row["scan"]
                counts[scene][check(row, graphs[scene])] += 1
                if i % 500000 == 0:
                    print("Checked", i, flush=True)
    totals = defaultdict(Counter)
    for k, cnt in counts.items():
        hm = re.fullmatch(r"[0-9]{5}-[A-Za-z0-9]{11}", k)
        family = ("human_semantics" if k in official else "mesh_only" if k in nav
                  else "hm3d_missing_mesh" if hm else "other")
        totals[family].update(cnt)
        totals[family].update(scenes=1, rows=sum(cnt.values()))
    if not official <= counts.keys():
        raise ValueError("Absent semantic buildings")
    result = dict(total=sum(sum(c.values()) for c in counts.values()), groups=totals, scenes=counts,
                  no_records=sorted(nav-counts.keys()), no_local_mesh=sorted(counts.keys()-nav))
    out.write_text(json.dumps(result, indent=2))
    print("Checked totals", result["total"], dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "inputs", "source", "out"):
        parser.add_argument(arg, type=Path)
    census(**vars(parser.parse_args()))
