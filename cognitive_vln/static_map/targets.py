"""Truth is computed on the complete recorded graph only, on CPU."""

import random
from collections import defaultdict, deque

import torch

from .data import KINDS, RELATIONS


def transitions(g, base):
    """Official MP3D conversion stores each verified *bidirectional* passage once."""
    neighbors = {i: set() for i in base}
    portals = defaultdict(set)
    for (a, b), r in zip(g['edge'].T.tolist(), g['rel'].tolist()):
        if RELATIONS[r] == 'connected_passage' and a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
        elif RELATIONS[r] == 'portal_region':
            if g['kind'][a] != KINDS.index('portal'):
                raise ValueError('Invalid portal endpoint')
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


def balanced_pairs(bucket, budget, seed):
    rng = torch.Generator().manual_seed(seed)
    groups = [(bucket == i).nonzero().flatten() for i in range(5)]
    groups = [v for v in groups if len(v)]
    if not groups:
        return bucket
    n = (budget + len(groups) - 1) // len(groups)
    return torch.stack([v[torch.randint(len(v), (n,), generator=rng)] for v in groups], 1).flatten()[
        :budget
    ]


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
        complete[i] = not members or (counts[i].sum() > 0 and all(annotated[a] for a in members))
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
    labels = g['label'].tolist()
    for a, b in g['edge'][:, g['rel'] == RELATIONS.index('object_approach')].T.tolist():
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


def build_targets(g, schema, seed=99173):
    rows = (g['kind'] == KINDS.index('region')).nonzero().flatten().tolist()
    rooms = set(g['base_region'].nonzero().flatten().tolist())
    index = {r: i for i, r in enumerate(rows)}
    objects = set((g['kind'] == KINDS.index('object')).nonzero().flatten().tolist())
    members = {i: set() for i in rooms}
    owners = defaultdict(set)
    for a, b in g['edge'][:, g['rel'] == RELATIONS.index('membership')].T.tolist():
        if b not in index:
            raise ValueError('Membership destination must be a region')
        if b in rooms:
            owners[a].add(b)
            if a in objects:
                members[b].add(a)
    vocab = {j: i for i, j in enumerate(schema['object_to_label'])}
    labels = [vocab.get(i, -1) for i in g['label'].tolist()]
    annotated = g['annotated'].tolist()
    args = (labels, annotated, len(vocab))
    region = content([members.get(r) for r in rows], *args)
    global_ = content([objects], *args)
    global_['stats'] = torch.tensor([[float(len(rooms))]])
    global_['stats_valid'] = torch.ones((1, 1), dtype=torch.bool)
    neighbors, ambiguous = transitions(g, rooms)
    topology = distances(neighbors, index)
    unassigned = sum(not owners[a] for a in objects)
    coverage = dict(
        objects=len(objects),
        base_regions=len(rooms),
        region_groups=len(rows) - len(rooms),
        annotated_objects=sum(annotated[a] for a in objects),
        known_class_objects=sum(labels[a] >= 0 for a in objects),
        unassigned_objects=unassigned,
        multi_region_objects=sum(len(owners[a]) > 1 for a in objects),
        membership_coverage=1 - unassigned / len(objects) if objects else None,
        known_empty=int(region['known_empty'].sum()),
        unknown_regions=int((~region['presence_valid'].any(1)).sum()) - (len(rows) - len(rooms)),
        ambiguous_portals=ambiguous,
        distance_support=torch.bincount(topology['bucket'], minlength=5).tolist(),
    )
    return dict(
        region=region,
        global_=global_,
        region_pairs=topology,
        instance_pairs=approach_candidates(g, seed),
        coverage=coverage,
    )


def to_device(t, device):
    if isinstance(t, dict):
        return {k: to_device(v, device) for k, v in t.items()}
    return t.to(device) if torch.is_tensor(t) else t
