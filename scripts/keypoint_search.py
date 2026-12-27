"""Choose the next physically executable segment from the joint distribution."""

from dataclasses import dataclass

import torch


@dataclass
class Plan:
    nodes: list
    finalists: list
    scored: int


def search(y):
    """Choose one segment. The runner-up is only for diagnostics."""
    rows = y.encoded.memory.rows
    first = y.points
    counts = first.isfinite().sum(1)
    lengths = (y.stop < 0) & (counts > 0)
    winners = first.argmax(1, keepdim=True)
    runner = first.scatter(1, winners, -torch.inf).argmax(1, keepdim=True)
    audit = torch.cat((winners, runner), 1)
    scores = first.gather(1, audit)
    sizes = lengths.tolist()
    sequences = [[node] if n else [] for node, n in zip(rows[winners[:, 0]].tolist(), sizes, strict=True)]
    return [
        Plan(sequence, list(zip(ids, values, strict=True))[:k] if n else [], k)
        for sequence, n, k, ids, values in zip(
            sequences, sizes, counts.tolist(), rows[audit].tolist(), scores.tolist(), strict=True,
        )
    ]
