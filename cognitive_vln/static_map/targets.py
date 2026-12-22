"""Clean targets, separate from the structural input."""

import random
import torch
from .candidates import Pools
from collections import defaultdict
from .data import RELATIONS
from .objectives import sample_edges


def approach_candidates(g, seed):
    positives = defaultdict(set)
    by_class = defaultdict(set)
    labels = g["label"].tolist()
    for a, b in g["edge"][:, g["rel"] == RELATIONS.index("object_approach")].T.tolist():
        positives[a].add(b)
        by_class[labels[a]].add(b)
    rng = random.Random(seed)
    pool = set().union(*positives.values())
    pairs, mask, group, hard = [], [], [], []
    for a, pos in sorted(positives.items()):
        same = sorted(by_class[labels[a]] - pos) if labels[a] >= 0 else []
        negatives = same or sorted(pool - pos)
        if not negatives:
            continue
        choices = sorted(pos) + rng.sample(negatives, min(8, len(negatives)))
        rng.shuffle(choices)
        for b in choices:
            group.append(len(hard))
            pairs.append((a, b))
            mask.append(b in pos)
        hard.append(bool(same))
    return dict(
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        positive=torch.tensor(mask, dtype=torch.bool),
        group=torch.tensor(group, dtype=torch.long),
        hard=torch.tensor(hard, dtype=torch.bool),
        attempted=len(positives),
    )


def to_device(t, device):
    if isinstance(t, dict):
        return {k: to_device(v, device) for k, v in t.items()}
    return t.to(device) if torch.is_tensor(t) else t


def random_links(pool, ids, seed):
    rng = random.Random(seed)
    pairs, rels, pos, groups, query = [], [], [], [], []
    for j in ids.tolist():
        a, b = pool.edges[j]
        r = pool.rel[j]
        available = pool.pool[pool.kinds[b]]
        excluded = pool.known[a, r] | {a}
        candidates = [
            v
            for v in rng.sample(available, min(len(available), 4 + len(excluded)))
            if v not in excluded
        ][:4]
        if not candidates:
            continue
        candidates.append(b)
        rng.shuffle(candidates)
        for v in candidates:
            pairs.append((a, v))
            rels.append(r)
            pos.append(v == b)
            groups.append(len(query))
        query.append(j)
    return dict(
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        relation=torch.tensor(rels, dtype=torch.long),
        positive=torch.tensor(pos, dtype=torch.bool),
        group=torch.tensor(groups, dtype=torch.long),
        query=torch.tensor(query, dtype=torch.long),
        attempted=len(ids),
    )


def build_targets(g, settings, seed):
    fixed = dict(
        local={
            k: g[k]
            for k in (
                "kind",
                "label",
                "categorical",
                "valid",
                "text",
                "x",
                "edge",
                "rel",
                "e",
                "ev",
            )
        },
    )

    pool = Pools(g)
    sampled = sample_targets(g, fixed, settings, seed, pool, training=False)
    ids = sampled["edges"]
    sampled.update(
        distance=pool.distance_candidates(ids, seed),
    )
    return sampled


def sample_targets(g, fixed, settings, seed, pool, *, training=True):
    """Reuse complete truths, never mutate the evaluation draws."""
    ids = sample_edges(
        g,
        torch.ones_like(g["rel"], dtype=torch.bool),
        settings["pair_budget"],
        seed,
        stratified=training,
    )
    return dict(
        local=fixed["local"],
        sample_seed=seed,
        edges=ids,
        instance_pairs=approach_candidates(g, seed),
        random=random_links(pool, ids, seed),
    )
