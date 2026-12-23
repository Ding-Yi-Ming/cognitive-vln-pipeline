"""Prepare auxiliary room-hop questions from the official ProcTHOR-10K train split.

The input is train.jsonl.gz from https://github.com/allenai/procthor-10k.
Use the static-map environment with NetworkX. Each output row refers to the
zero-based source line. Each question records start, goal, hop distance and
all shortest first hops. Shape numbers group isomorphic room graphs, first
without, then with room types. They can be used for balanced sampling.
These examples contain no instructions or collision-checked agent paths.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx


def room_graph(house):
    """Keep only explicitly open internal doors, doorframes and paired openings."""
    graph = nx.Graph()
    for room in house["rooms"]:
        node = room["id"]
        if node in graph:
            raise ValueError("Repeated room")
        graph.add_node(node, kind=room["roomType"])
    for door in house["doors"]:
        a, b = door["room0"], door["room1"]
        if a == b or a not in graph or b not in graph:
            continue
        if door.get("openness") == 1 or (
            door["assetId"].startswith("Doorframe") and "openness" not in door
        ):
            graph.add_edge(a, b)
    openings = defaultdict(set)
    for wall in house["walls"]:
        if not wall.get("empty") or wall["roomId"] not in graph:
            continue
        footprint = frozenset((p["x"], p["z"]) for p in wall["polygon"])
        if len(footprint) == 2:
            openings[footprint].add(wall["roomId"])
    for incident in openings.values():
        if len(incident) == 2:
            graph.add_edge(*incident)
    return graph


def junctions(graph):
    """Use the same hop ranges and all valid next rooms as the static map loss."""
    for goal, dist in nx.all_pairs_shortest_path_length(graph, cutoff=3):
        for start, hops in dist.items():
            if hops not in (2, 3):
                continue
            good = sorted(v for v in graph[start] if dist.get(v) == hops - 1)
            if good and len(good) < graph.degree[start]:
                yield [start, goal, hops, good]


class Shapes:
    """Count exact isomorphism classes. Ignore room IDs, coordinates and furniture."""

    def __init__(self, typed):
        self.groups = defaultdict(list)
        self.match = (
            nx.algorithms.isomorphism.categorical_node_match("kind", "")
            if typed
            else None
        )
        self.count = 0

    def index(self, graph):
        signature = tuple(
            sorted(
                (deg, graph.nodes[v]["kind"] if self.match else "")
                for v, deg in graph.degree
            )
        )
        group = self.groups[signature]
        for number, old in group:
            if nx.is_isomorphic(old, graph, node_match=self.match):
                return number
        self.count += 1
        group.append((self.count, graph))
        return self.count


def prepare(source, output):
    if source.name != "train.jsonl.gz":
        raise ValueError("Expected the official training split")
    plain, typed = Shapes(False), Shapes(True)
    sizes, types, counts, frequency = Counter(), Counter(), Counter(), Counter()
    output.mkdir(exist_ok=True, parents=True)
    pending = output / "junctions.jsonl.tmp"
    with gzip.open(source, "rt", encoding="utf-8") as stream, pending.open("w") as out:
        for index, line in enumerate(stream):
            house = json.loads(line)
            graph = room_graph(house)
            sizes[len(graph)] += 1
            counts["houses"] += 1
            counts["rooms"] += len(graph)
            types.update(nx.get_node_attributes(graph, "kind").values())
            if not graph or not nx.is_connected(graph):
                counts["disconnected"] += 1
                continue
            questions = list(junctions(graph))
            if not questions:
                counts["no_choice"] += 1
                continue
            group = plain.index(graph)
            frequency[group] += 1
            counts["eligible_houses"] += 1
            counts["eligible_rooms"] += len(graph)
            counts["questions"] += len(questions)
            counts["multiple_answers"] += sum(len(q[-1]) > 1 for q in questions)
            counts["cyclic_houses"] += graph.number_of_edges() >= len(graph)
            record = {
                "train_index": index,
                "shape": group,
                "typed_shape": typed.index(graph),
                "rooms": nx.get_node_attributes(graph, "kind"),
                "edges": sorted(graph.edges),
                "questions": questions,
            }
            print(json.dumps(record, separators=(",", ":")), file=out)
    if counts["houses"] != 10000:
        raise ValueError("Incomplete ProcTHOR training split")
    summary = {
        "counts": counts,
        "sizes": dict(sorted(sizes.items())),
        "room_types": types,
        "eligible_shapes": plain.count,
        "eligible_typed_shapes": typed.count,
        "most_common_shape_counts": [n for _, n in frequency.most_common(10)],
    }
    pending.replace(output / "junctions.jsonl")
    (output / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    prepare(args.source, args.out)
