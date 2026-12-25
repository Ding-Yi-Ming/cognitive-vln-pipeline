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
    first = y.points[:, 0]
    counts = first.isfinite().sum(1)
    lengths = (y.length.argmax(1) + 1).masked_fill((y.stop >= 0) | (counts == 0), 0)

    # Rows are sorted by node id, so argmax resolves ties deterministically.
    winners = y.points.argmax(-1)
    nodes = rows[winners]
    # The runner-up is diagnostic only. Never use a shortlist for the decision.
    runner = first.scatter(1, winners[:, :1], -torch.inf).argmax(1, keepdim=True)
    audit = torch.cat((winners[:, :1], runner), 1)
    scores = first.gather(1, audit)
    plans = []
    for sequence, n, k, ids, values in zip(
        nodes.tolist(),
        lengths.tolist(),
        counts.tolist(),
        rows[audit].tolist(),
        scores.tolist(),
        strict=True,
    ):
        finalists = list(zip(ids, values, strict=True))[:k] if n else []
        plans.append(Plan(sequence[:n], finalists, k))
    return plans
