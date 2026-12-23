"""C-only questions. Targets are built on CPU, outside the encoder."""

from collections import defaultdict
from bisect import bisect_left
from itertools import combinations
import math

import torch
from torch import nn
from .data import DISCRETE, KINDS
from .spatial import SpatialKeys, position_basis
from .map_index import BOUNDARY, DIRECT, DERIVED

FAMILIES = (
    "color",
    "material",
    "shape",
    "near",
    "object_cell",
    "portal_cell",
    "approach_cell",
)
NEAR_M = 1.5
CENTER_M = 1.0


class FactHead(nn.Module):
    """Questions contain only family, subject class and argument, never an instance ID."""

    def __init__(self, dim, schema):
        super().__init__()
        classes = len(schema["object_labels"])
        self.keys = SpatialKeys(classes, dim)
        self.position = nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            self.position.weight.copy_(position_basis().T)
        self.place = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 9))
        self.proximity = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 1))
        self.family = nn.Embedding(len(FAMILIES), 32)
        self.subject = nn.Embedding(classes + 1, 32)
        self.argument = nn.Embedding(max(9, classes, len(schema["attrs"]) + 2), 32)
        self.score = nn.Sequential(
            nn.Linear(dim + 96, 128), nn.GELU(), nn.Linear(128, 1)
        )

    def locations(self, content, room, category, count):
        # The inventory estimate comes solely from C. Reconstruct each
        # occurrence once per requested pair of room and category.
        pair, scatter = torch.stack([room, category], 1).unique(
            dim=0, return_inverse=True
        )
        r, a = pair.T
        n = count[r, a]
        width = int(n.max())
        rank = torch.arange(width, device=n.device)
        valid = rank[None] < n[:, None]
        row, repeat = torch.where(valid)
        keys = self.keys(a[row], repeat)
        code = (keys * content[r[row], None]).sum(-1)
        point = self.position(code).clamp(-6, 6).sinh()
        result = point.new_zeros((len(n), width, 3))
        result[row, repeat] = point
        return result[scatter], valid[scatter]

    def forward(self, content, questions, logcount):
        r, family, subject, argument = questions.unbind(1)
        q = torch.cat(
            (
                content[r],
                self.family(family),
                self.subject(subject),
                self.argument(argument),
            ),
            1,
        )
        score = self.score(q).flatten().float()
        count = logcount.detach().expm1().round().clamp(1, content.size(1)).long()
        for name in ("near", "object_cell"):
            select = (family == FAMILIES.index(name)).nonzero().flatten()
            if not len(select):
                continue
            room = r[select]
            a, b = subject[select], argument[select]
            left, valid = self.locations(content, room, a, count)
            if name == "object_cell":
                logits = (
                    self.place(left)
                    .gather(2, b[:, None, None].expand(-1, left.size(1), 1))
                    .squeeze(-1)
                )
                prediction = logits.masked_fill(~valid, -torch.inf).amax(-1)
            else:
                right, other = self.locations(content, room, b, count)
                diff = left[:, :, None] - right[:, None, :]
                distance = diff.norm(dim=-1).masked_fill(
                    ~(valid[:, :, None] & other[:, None, :]), torch.inf
                )
                nearest = distance.amin((1, 2))
                prediction = self.proximity(nearest[:, None]).flatten()
            score = score.index_copy(0, select, prediction.float())
        return score


def build_facts(g, index, members, labels, schema):
    questions, answers, comparable = [], [], []
    attrs = defaultdict(list)
    for value, entry in enumerate(schema["attrs"], 2):
        slot, raw = entry.split(":", 1)
        key = DISCRETE[int(slot)]
        if key in FAMILIES[:3] and raw.strip().lower() not in {
            "",
            "unknown",
            "none",
            "null",
            "n/a",
            "unspecified",
            "unlabeled",
            "?",
        }:
            attrs[key].append(value)
    xyz = g["coordinates"].tolist()
    ok = g["valid"][:, :3].tolist()
    kinds = g["kind"].tolist()
    sentinel = len(schema["object_labels"])

    def xz(node):
        if ok[node][0] and ok[node][2]:
            return xyz[node][0], xyz[node][2]

    for r, node in enumerate(index["region_rows"].tolist()):
        objects = members[r]
        complete = objects is not None and all(labels[a] >= 0 for a in objects)
        comparable.append(complete)
        if not index["base_region_mask"][r]:
            continue

        def ask(name, subject, argument, yes, known):
            if yes or known:
                questions.append((r, FAMILIES.index(name), subject, argument))
                answers.append(yes)

        center = xz(node)

        def grid(name, subject, nodes, known):
            if center is None or not nodes:
                return
            cells = set()
            for a in nodes:
                point = xz(a)
                if point is None:
                    known = False
                    continue
                dx, dz = (v - c for v, c in zip(point, center))
                cells.add(
                    3 * (1 + int(dz > CENTER_M) - int(dz < -CENTER_M))
                    + 1
                    + int(dx > CENTER_M)
                    - int(dx < -CENTER_M)
                )
            for cell in range(9):
                ask(name, subject, cell, cell in cells, known)

        start, end = index["region_member_ptr"][r : r + 2].tolist()
        for name, kind, mask in (
            ("portal_cell", "portal", BOUNDARY),
            ("approach_cell", "approach", DIRECT | DERIVED),
        ):
            rows = [
                a
                for a, source in zip(
                    index["region_member_rows"][start:end].tolist(),
                    index["region_member_source"][start:end].tolist(),
                )
                if source & mask and kinds[a] == KINDS.index(kind)
            ]
            grid(name, sentinel, rows, True)
        groups = defaultdict(list)
        for a in sorted(objects or ()):
            if labels[a] >= 0:
                groups[labels[a]].append(a)
        for cls, rows in sorted(groups.items()):
            grid("object_cell", cls, rows, complete)
            for key, values in attrs.items():
                observed = set(g["categorical"][rows, DISCRETE.index(key)].tolist())
                for value in values:
                    ask(
                        key,
                        cls,
                        value,
                        value in observed,
                        complete and observed.issubset(values),
                    )
        for a, b in combinations(sorted(groups), 2):
            left, right = groups[a], groups[b]
            known = complete and all(all(ok[n]) for n in left + right)
            near = any(
                math.dist(xyz[u], xyz[v]) <= NEAR_M
                for u in left
                if all(ok[u])
                for v in right
                if all(ok[v])
            )
            ask("near", a, b, near, known)
    return dict(
        questions=torch.tensor(questions, dtype=torch.long).reshape(-1, 4),
        answers=torch.tensor(answers, dtype=torch.bool),
        comparable=torch.tensor(comparable, dtype=torch.bool),
    )


def report(x):
    # A signature is used only for evaluation pairing, never passed to FactHead.
    groups = defaultdict(lambda: [[], []])
    correct = defaultdict(list)
    scores = x["fact_score"]
    y = x["fact_answer"]
    queries = x["fact_query"]
    signatures = [
        tuple(row) if ok else None
        for row, ok in zip(x["truth"].tolist(), x["fact_match"].tolist())
    ]
    for q, answer, score, r in zip(
        queries.tolist(), y.tolist(), scores.tolist(), x["fact_row"].tolist()
    ):
        if signatures[r] is not None:
            groups[(*q, signatures[r])][int(answer)].append(score)
    for key, (neg, pos) in groups.items():
        if neg and pos:
            ordered = sorted(neg)

            correct[key[0]].append(
                (sum(bisect_left(ordered, p) for p in pos), len(pos) * len(neg))
            )
    result = {}
    for j, name in enumerate(FAMILIES):
        valid = queries[:, 0] == j
        truth = y[valid]
        pred = scores[valid] > 0
        tp = int((truth & pred).sum())
        n = len(pred)
        pairs = sum(k for _, k in correct[j])
        result[name] = dict(
            n=n,
            positive=int(truth.sum()),
            accuracy=float((pred == truth).float().mean()) if n else None,
            f1=2 * tp / int(truth.sum() + pred.sum()) if truth.any() else None,
            matched_pairs=pairs,
            matched_strict_accuracy=sum(k for k, _ in correct[j]) / pairs
            if pairs
            else None,
        )
    return result
