"""Clean targets, separate from the structural input."""

import random
import torch
from .candidates import Pools
from collections import defaultdict, deque
from .data import RELATIONS
from .objectives import sample_edges
from .data import KINDS
from .map_index import DIRECT
from .facts import build_facts


def transitions(g, base):
    """Official MP3D conversion stores each verified *bidirectional* passage once."""
    neighbors = {i: set() for i in base}
    portals = defaultdict(set)
    for (a, b), r in zip(g["edge"].T.tolist(), g["rel"].tolist()):
        if RELATIONS[r] == "connected_passage" and a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
        elif RELATIONS[r] == "portal_region":
            if g["kind"][a] != KINDS.index("portal"):
                raise ValueError("Invalid portal endpoint")
            portals[a].add(b)
    ambiguous = 0
    for adjacent in portals.values():
        if len(adjacent) == 2 and adjacent <= neighbors.keys():
            a, b = adjacent
            neighbors[a].add(b)
            neighbors[b].add(a)
        else:
            ambiguous += 1
    return neighbors, ambiguous


def distances(neighbors, index):
    pairs, buckets = [], []
    for a in sorted(neighbors):
        q, dist = deque([a]), {a: 0}
        while q:
            u = q.popleft()
            for v in neighbors[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for b in sorted(neighbors):
            if b > a:
                pairs.append((index[a], index[b]))
                buckets.append(min(dist[b], 4) - 1 if b in dist else 4)
    return dict(
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        bucket=torch.tensor(buckets, dtype=torch.long),
    )


def content(rows, labels, annotated, c):
    counts = torch.zeros((len(rows), c))
    complete = torch.zeros(len(rows), dtype=torch.bool)
    empty = torch.zeros_like(complete)
    for i, members in enumerate(rows):
        if members is None:  # a parent group or unknown inventory
            continue
        empty[i] = not members
        for a in members:
            if labels[a] >= 0:
                counts[i, labels[a]] += 1
        # A named OOV label cannot equal an in-vocabulary class. An unnamed
        # instance can. An inventory with only unknown classes is never negative.
        complete[i] = not members or (
            counts[i].sum() > 0 and all(annotated[a] for a in members)
        )
    positive = counts > 0
    valid = complete[:, None].expand_as(counts)
    return dict(
        counts=counts,
        presence=positive,
        count_valid=valid,
        presence_valid=valid | positive,
        known_empty=empty,
    )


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


def build_targets(g, i, schema, settings, seed):
    rooms = i["region_rows"].tolist()
    members = []
    ptr = i["region_member_ptr"]
    for r, node in enumerate(rooms):
        if not i["base_region_mask"][r] or not g["inventory_known"][node]:
            members.append(None)
            continue
        members.append(
            {
                a
                for j in range(int(ptr[r]), int(ptr[r + 1]))
                if int(i["region_member_source"][j]) & DIRECT
                and g["kind"][a := int(i["region_member_rows"][j])]
                == KINDS.index("object")
            }
        )
    vocab = {v: j for j, v in enumerate(schema["object_to_label"])}
    labels = [vocab.get(x, -1) for x in g["label"].tolist()]
    region = content(members, labels, g["annotated"].tolist(), len(vocab))
    base = {j for j in rooms if g["base_region"][j]}
    neighbors, ambiguous = transitions(g, base)
    pairs = distances(neighbors, {j: r for r, j in enumerate(rooms)})
    fixed = dict(
        facts=build_facts(g, i, members, labels, schema),
        region=region,
        region_pairs=pairs,
        ambiguous_portals=ambiguous,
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
        hard=pool.candidates(ids, "hard_same_region", seed),
        distance=pool.candidates(ids, "hard_distance", seed),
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
    k = len(fixed["region_pairs"]["bucket"])
    return dict(
        **{
            key: fixed[key]
            for key in ("local", "facts", "region", "region_pairs", "ambiguous_portals")
        },
        sample_seed=seed,
        region_sample=torch.randperm(k, generator=torch.Generator().manual_seed(seed))[
            : settings["region_pair_budget"]
        ],
        edges=ids,
        instance_pairs=approach_candidates(g, seed),
        random=random_links(pool, ids, seed),
    )
