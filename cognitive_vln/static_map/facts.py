"""C-only questions. Targets are built on CPU, outside the encoder."""

from collections import defaultdict
from bisect import bisect_left
from itertools import combinations
import math

import torch
from torch import nn
from .data import DISCRETE, KINDS
from .inventory import codebook, layout, KEY_WIDTH, SLOT_WIDTH
from .map_index import BOUNDARY, DIRECT, DERIVED
from .spatial import approach_capacity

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

    def __init__(self, dim, schema, maximum):
        super().__init__()
        classes = len(schema["object_labels"])
        self.free, self.slots = layout(dim, classes, maximum)
        self.approach_slots = approach_capacity(self.free)
        self.register_buffer("keys", codebook(classes))
        # Learn interval widths and proximity range only from training questions.
        self.spatial_scale = nn.Parameter(torch.zeros(3))
        self.family = nn.Embedding(len(FAMILIES), 32)
        self.subject = nn.Embedding(classes + 1, 32)
        self.argument = nn.Embedding(max(9, classes, len(schema["attrs"]) + 2), 32)
        self.score = nn.Sequential(
            nn.Linear(dim + 96, 128), nn.GELU(), nn.Linear(128, 1)
        )

    def place(self, xz, cell):
        # Signed margins for a shared left/center/right classifier on each axis.
        axis = torch.stack([cell % 3, cell // 3], -1)[:, None, :] - 1
        widths = 0.75 + 8 * self.spatial_scale[:2]
        signed = torch.where(axis == 0, widths - xz.abs(), xz * axis - widths)
        return 16 * signed.amin(-1)

    def forward(self, content, questions):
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
        # Only the compact instance vectors in C are accessible to this head.
        slots = content[:, -self.slots * SLOT_WIDTH :].reshape(
            len(content), self.slots, SLOT_WIDTH
        )
        keys = slots[:, :, :KEY_WIDTH]
        position = slots[:, :, KEY_WIDTH:].clamp(-8, 8).sinh()
        if self.approach_slots:
            n = self.approach_slots
            field = content[:, self.free - 2 * n - 1 : self.free]
            count = (field[:, 0] * n).round()
            coords = field[:, 1:].reshape(len(content), n, 2).clamp(-8, 8).sinh()
            pick = torch.where(family == FAMILIES.index("approach_cell"))[0]
            room = r[pick]
            logits = self.place(coords[room], argument[pick])
            blank = torch.arange(n, device=content.device)[None] >= count[room, None]
            prediction = logits.masked_fill(blank, -60).amax(1)
            score = score.index_copy(
                0,
                pick,
                torch.where(
                    count[room] > 0, prediction + 0.05 * score[pick], score[pick]
                ),
            )
        for name in ("near", "object_cell"):
            select = (family == FAMILIES.index(name)).nonzero().flatten()
            if not len(select):
                continue
            room = r[select]
            a, b = subject[select], argument[select]

            def match(category):
                return -100 * (keys[room] - self.keys[category, None]).square().sum(-1)

            left = match(a)
            if name == "object_cell":
                # Learn the relative spatial cells from training questions.
                logits = self.place(position[room, :, ::2], b)
                prediction = (logits + left).amax(1)
                known = left.amax(1) > -15
            else:
                right = match(b)
                delta = position[:, :, None, :] - position[:, None, :, :]
                distance = delta.norm(dim=-1, keepdim=True)
                logits = 12 * (
                    0.9 + 8 * self.spatial_scale[2] - distance.squeeze(-1)[room]
                )
                prediction = (logits + left[:, :, None] + right[:, None, :]).amax(
                    (1, 2)
                )
                known = (left.amax(1) > -15) & (right.amax(1) > -15)
            original = score[select]
            score = score.index_copy(
                0, select, torch.where(known, prediction + 0.05 * original, original)
            )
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
