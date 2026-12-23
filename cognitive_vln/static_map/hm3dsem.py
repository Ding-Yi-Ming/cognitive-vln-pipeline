"""HM3DSem v0.2 public object memberships for ScaleVLN training buildings.

A semantic region and a navmesh patch have unrelated IDs. The semantic
graphs use aligned object boxes, with no assumed passages or room names.
"""

import argparse
import csv
import io
import random
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from .common import load, read, save
from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS, text_of
from .dataset import Dataset, file_version
from .evaluation import precision
from .facts import FAMILIES, build_facts
from .map_index import build_index
from .objectives import binary_balanced
from .scalevln import ScaleTopology
from .targets import to_device
from .text import CHECKPOINTS, encode
from .views import clean_view, inputs

SOURCE = "matterport/habitat-matterport-3dresearch/statistics/HM3DSem-v0.2"
# Type proposals are object-based votes. They receive less weight than observed contents.
CONTENT_WEIGHT, PROPOSAL_WEIGHT = 0.25, 0.01


def records(root, scenes, schema, geometry):
    with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        split = {r["scene"]: r["split"] for r in csv.DictReader(f)}
    if not scenes or any(split.get(s) != "train" for s in scenes):
        raise ValueError("Expected only HM3D training buildings")

    def table(z, suffix):
        name = f"Per_Scene_Region_{suffix}.csv"
        found = {}
        with z.open(name) as f:
            for row in csv.reader(
                io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
            ):
                if not row or row[0] not in scenes:
                    continue
                key = row[0], int(row[1])
                if key in found:
                    raise ValueError("Repeated HM3DSem region")
                found[key] = row
        return found

    with ZipFile(root / "statistics" / "HM3DSem-v0.2.zip") as z:
        neighborhoods = table(z, "Neighborhoods")
        proposals = table(z, "Weighted_Votes")
    if not neighborhoods or neighborhoods.keys() != proposals.keys():
        raise ValueError("Mismatched HM3DSem region keys")
    classes = {v: i for i, v in enumerate(schema["object_labels"])}
    rooms = {v: i for i, v in enumerate(schema["labels"]) if v not in classes}
    if {scene for scene, _ in neighborhoods} != set(geometry):
        raise ValueError("Semantic cache and official buildings disagree")
    result, seen, positions = {}, set(), {}
    for key, row in sorted(neighborhoods.items()):
        scene, rid = key
        objects = []
        items = row[4].split(":")
        if len(items) != int(row[3]):
            raise ValueError("HM3DSem instance count mismatch")
        for item in items:
            tag, sep, iid = item.rpartition("_")
            if not sep or not iid.isdigit() or not tag or (scene, int(iid)) in seen:
                raise ValueError("Invalid or repeated HM3DSem object")
            seen.add((scene, int(iid)))
            if tag in classes:
                objects.append(classes[tag])
                box = geometry[scene]["boxes"].get(iid)
                positions.setdefault(scene, []).append(box)
        if not objects:
            continue  # No recognized class does not mean an empty room.
        vote = proposals[key][-1].strip().lower()
        if vote == "rec room":
            vote = "recreation room"
        # Ties, unknowns and ambiguous hallway/stairwell labels get no target.
        result.setdefault(scene, []).append((rid, objects, rooms.get(vote, -1)))
    if not result:
        raise ValueError("No recognized objects")
    return result, positions


def prepare(root, scale, train, models, device, output, boxes):
    if train.split != "train":
        raise ValueError("Training split required")
    geometry = read(boxes)
    data, positions = records(root, set(scale.scenes), train.schema, geometry["scenes"])
    objects = train.schema["object_labels"]
    texts = [text_of("object", {"name": v, "category": v}) for v in objects]
    # The generic region token is identical for every example.
    vectors, meta = encode("neobert", texts + [text_of("region", {})], models, device)
    save(
        output,
        {
            "source": SOURCE,
            "data": data,
            "boxes": positions,
            "audit": geometry["summary"],
            "objects": objects,
            "labels": train.schema["labels"],
            "vectors": vectors,
            "text": meta,
        },
    )


def semantic_graph(rooms, schema, vectors, boxes):
    r = len(rooms)
    objects = torch.tensor([o for _, row, _ in rooms for o in row], dtype=torch.long)
    n = len(objects)
    owner = torch.repeat_interleave(
        torch.arange(r), torch.tensor([len(row) for _, row, _ in rooms])
    )
    size = n + r
    kind = torch.full((size,), KINDS.index("object"), dtype=torch.long)
    kind[n:] = KINDS.index("region")
    raw = {
        "x": torch.zeros(size, len(FIELDS)),
        "valid": torch.zeros(size, len(FIELDS), dtype=torch.bool),
        "kind": kind,
        "edge": torch.stack([torch.arange(n), n + owner]),
        "rel": torch.full((n,), RELATIONS.index("membership"), dtype=torch.long),
        "e": torch.zeros(n, len(EDGE_FIELDS)),
        "ev": torch.zeros(n, len(EDGE_FIELDS), dtype=torch.bool),
        "group": torch.arange(n),
        "pairs": n,
        "base_region": kind == KINDS.index("region"),
        "inventory_known": torch.zeros(size, dtype=torch.bool),
        "ids": list(range(size)),
        "labels": [None] * size,
        "attrs": [[None] * len(DISCRETE)] * size,
        "origins": ["unknown"] * size,
        "decision_flags": torch.zeros(size, 2, dtype=torch.bool),
        "decision_features": torch.empty(0, 6),
        "decision_edges": torch.empty(2, 0, dtype=torch.long),
    }
    known = torch.tensor([b is not None for b in boxes], dtype=torch.bool)
    x = raw["x"]
    x[:n, :6] = torch.tensor([b if b is not None else [0.0] * 6 for b in boxes])
    raw["valid"][:n, :6] = known[:, None]
    # Same member-centroid convention as the base maps.
    support = torch.bincount(owner[known], minlength=r)
    x[n:, :3].index_add_(0, owner, x[:n, :3])
    x[n:, :3] /= support.clamp_min(1)[:, None]
    raw["valid"][n:, :3] = (support > 0)[:, None]
    raw["origins"][n:] = [
        "member_centroid" if v else "unknown" for v in support.tolist()
    ]
    text = torch.cat([vectors[objects], vectors[-1:].expand(r, -1)])
    g = inputs(raw, schema, text)
    k = len(schema["object_labels"])
    counts = torch.bincount(owner * k + objects, minlength=r * k).view(r, k).float()
    index = build_index(g)
    # Withhold spatial questions for an entire category in a room if any
    # one of its instances lacks an unambiguous 3-D position.
    incomplete = set(zip(owner[~known].tolist(), objects[~known].tolist()))
    members = [[] for _ in rooms]
    for i, (rid, cat) in enumerate(zip(owner.tolist(), objects.tolist())):
        if (rid, cat) not in incomplete:
            members[rid].append(i)
    facts = build_facts(g, index, members, objects.tolist(), dict(schema, attrs=[]))
    return g, index, counts, torch.tensor([v for _, _, v in rooms]), facts


class SemanticRegions:
    def __init__(self, path, scale, train):
        bundle = load(path)
        self.schema = train.schema
        self.data = bundle["data"]
        self.boxes = bundle["boxes"]
        if self.boxes.keys() != self.data.keys():
            raise ValueError("Mismatched semantic scenes")
        self.scenes = sorted(self.data)
        self.vectors = bundle["vectors"]
        meta = bundle["text"]
        objects = self.schema["object_labels"]
        if (
            train.split != "train"
            or bundle["source"] != SOURCE
            or not self.scenes
            or not set(self.scenes).issubset(scale.scenes)
            or bundle["objects"] != objects
            or bundle["labels"] != self.schema["labels"]
            or (meta["checkpoint"], meta["revision"]) != CHECKPOINTS["neobert"]
            or self.vectors.shape != (len(objects) + 1, train.meta["dimension"])
            or not torch.allclose(
                self.vectors.norm(dim=1), torch.ones(len(objects) + 1), atol=1e-5
            )
        ):
            raise ValueError("Invalid semantic training cache")
        for scene, rooms in self.data.items():
            boxes = self.boxes[scene]
            if len(boxes) != sum(len(row) for _, row, _ in rooms):
                raise ValueError("Misaligned object bounds")
            visible = torch.tensor([b for b in boxes if b is not None])
            if (
                visible.ndim != 2
                or visible.shape[1] != 6
                or not torch.isfinite(visible).all()
                or (visible[:, 3:] < 0).any()
            ):
                raise ValueError("Invalid object bounds")
            if (
                not rooms
                or len({x[0] for x in rooms}) != len(rooms)
                or any(
                    not row
                    or min(row) < 0
                    or max(row) >= len(objects)
                    or not -1 <= vote < len(bundle["labels"])
                    or (vote >= 0 and bundle["labels"][vote] in objects)
                    for _, row, vote in rooms
                )
            ):
                raise ValueError("Invalid semantic memberships or room target")
        rows = [x for rooms in self.data.values() for x in rooms]
        self.contract = {
            "source": SOURCE,
            "version": file_version(path),
            "scenes": self.scenes,
            "rooms": len(rows),
            "localized": sum(
                b is not None for group in self.boxes.values() for b in group
            ),
            "audit": bundle["audit"],
            "proposals": sum(v >= 0 for _, _, v in rows),
            "objects": sum(len(x) for _, x, _ in rows),
            "classes": len({o for _, x, _ in rows for o in x}),
            "content_weight": CONTENT_WEIGHT,
            "proposal_weight": PROPOSAL_WEIGHT,
        }

    def batches(self, steps, seed):
        names = self.scenes.copy()
        random.Random(seed).shuffle(names)
        return [names[i::steps] for i in range(steps)]

    def loss(self, name, enc, head, cfg, device, seed):
        g, idx, counts, vote, facts = semantic_graph(
            self.data[name], self.schema, self.vectors, self.boxes[name]
        )
        counts, vote = counts.to(device), vote.to(device)
        with precision(device, cfg["training"]["precision"]):
            mem = enc(clean_view(to_device(g, device)), to_device(idx, device))
            presence, estimate = head.contents(mem.region_content)
            scores = head.category(mem.region_content).float()
        q, y = facts["questions"], facts["answers"]
        rng = torch.Generator().manual_seed(seed)
        samples = []
        for task in ("near", "object_cell"):
            rows = (q[:, 1] == FAMILIES.index(task)).nonzero().flatten()
            samples.append(
                rows[
                    torch.randperm(len(rows), generator=rng)[
                        : cfg["training"]["region_pair_budget"]
                    ]
                ]
            )
        selected = torch.cat(samples)
        q, y = q[selected].to(device), y[selected].to(device)
        spatial = mem.region_content.sum() * 0
        if len(q):
            logits = head.facts(mem.region_content, q)
            error = F.binary_cross_entropy_with_logits(
                logits, y.float(), reduction="none"
            )
            losses = [
                binary_balanced(error, q[:, 1] == FAMILIES.index(task), y)
                for task, rows in zip(("near", "object_cell"), samples)
                if len(rows)
            ]
            spatial = torch.stack(losses).mean()
        positive = counts > 0
        # Only reconstruct the supplied inventory, over classes observed in this building.
        mask = positive.any(0).expand_as(positive)
        exists = binary_balanced(
            F.binary_cross_entropy_with_logits(
                presence, positive.float(), reduction="none"
            ),
            mask,
            positive,
        )
        number = binary_balanced(
            F.smooth_l1_loss(estimate, counts.log1p(), reduction="none"), mask, positive
        )
        valid = vote >= 0
        proposal = F.cross_entropy(
            scores, vote, ignore_index=-1, reduction="sum"
        ) / valid.sum().clamp_min(1)
        w = cfg["loss_weights"]
        loss = (
            CONTENT_WEIGHT
            * (
                w["region_presence"] * exists
                + w["region_count"] * number
                + w["region_facts"] * spatial
            )
            + PROPOSAL_WEIGHT * proposal
        )
        metrics = torch.stack(
            [
                loss.detach(),
                exists.detach(),
                number.detach(),
                proposal.detach(),
                ((scores.argmax(-1) == vote) & valid).sum(),
                valid.sum(),
                counts.sum(),
                spatial.detach(),
                counts.new_tensor(len(q)),
            ]
        )
        return loss, metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("official", "prepared", "scalevln", "models", "out", "boxes"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    a = cli.parse_args()
    train = Dataset(a.prepared, "train", "neobert")
    scale = ScaleTopology(a.scalevln, train)
    prepare(a.official, scale, train, a.models, a.device, a.out, a.boxes)
    print(SemanticRegions(a.out, scale, train).contract, flush=True)
