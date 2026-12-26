"""Decode a rolling plan from globally scored point logits."""

from dataclasses import dataclass

import torch


@dataclass
class Plan:
    nodes: list
    finalists: list
    scored: int


def search(y):
    """Maximize each slot over the complete point axis; log two scores for audit."""
    rows = y.encoded.memory.rows
    first = y.points
    counts = first.isfinite().sum(1)
    lengths = (y.length.argmax(1) + 1).masked_fill((y.stop >= 0) | (counts == 0), 0)
    winners = first.argmax(1, keepdim=True)
    runner = first.scatter(1, winners, -torch.inf).argmax(1, keepdim=True)
    audit = torch.cat((winners, runner), 1)
    scores = first.gather(1, audit)
    sizes = lengths.tolist()
    pairs = [(i, h) for i, n in enumerate(sizes) for h in range(1, n)]
    sequences = [[node] if n else [] for node, n in zip(rows[winners[:, 0]].tolist(), sizes, strict=True)]
    if pairs:
        indices = torch.tensor(pairs, device=first.device).T
        future = rows[y.scores(*indices).argmax(1)].tolist()
        for (i, _), node in zip(pairs, future, strict=True):
            sequences[i].append(node)
    return [
        Plan(sequence, list(zip(ids, values, strict=True))[:k] if n else [], k)
        for sequence, n, k, ids, values in zip(
            sequences, sizes, counts.tolist(), rows[audit].tolist(), scores.tolist(), strict=True,
        )
    ]
