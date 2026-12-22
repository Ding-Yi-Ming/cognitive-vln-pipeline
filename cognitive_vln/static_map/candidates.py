import random
from collections import defaultdict
import numpy as np
import torch
from .data import KINDS, RELATIONS


class Pools:
    def __init__(self, g):
        self.kinds = g["kind"].tolist()
        self.edges, self.rel = g["edge"].T.tolist(), g["rel"].tolist()
        self.coords = g["coordinates"].numpy()
        self.valid = g["valid"][:, :3].all(1).numpy()
        self.pool, self.known = defaultdict(list), defaultdict(set)
        rooms = defaultdict(set)
        for i, k in enumerate(self.kinds):
            self.pool[k].append(i)
            if k == KINDS.index("region"):
                rooms[i].add(i)
        for (a, b), r in zip(self.edges, self.rel):
            self.known[a, r].add(b)
            if RELATIONS[r] == "connected_passage":
                self.known[b, r].add(a)
            if RELATIONS[r] == "membership":
                rooms[a].add(b)
        for (a, b), r in zip(self.edges, self.rel):
            if RELATIONS[r] == "object_approach":
                rooms[b].update(rooms[a])
            if RELATIONS[r] == "portal_region":
                rooms[a].add(b)
        self.rooms = rooms
        from .targets import transitions

        self.adjacent, _ = transitions(g, g["base_region"].nonzero().flatten().tolist())
        self.near = defaultdict(set)
        for i, regions in rooms.items():
            for room in regions:
                self.near[room, self.kinds[i]].add(i)
        self.distance = {}

    def candidates(self, ids, protocol, seed):
        rng = random.Random(seed)
        chosen, group, positive, relations, queries = [], [], [], [], []
        for i in ids.tolist():
            a, b = self.edges[i]
            r, kind = self.rel[i], self.kinds[b]
            blocked = self.known[a, r] | {a}
            pool = self.pool[kind]
            if protocol == "hard_same_region":
                # Match the true endpoint's local context. Region destinations use adjacent rooms.
                near = set()
                for room in self.rooms[b]:
                    near.update(self.near[room, kind])
                    if kind == KINDS.index("region"):
                        near.update(self.adjacent.get(room, ()))
                pool = sorted(near)
            if protocol == "hard_distance":
                if not self.valid[a] or not self.valid[b]:
                    continue
                key = a, kind
                if key not in self.distance:
                    values = np.asarray(pool)
                    values = values[self.valid[values]]
                    dist = np.linalg.norm(self.coords[values] - self.coords[a], axis=1)
                    order = np.argsort(dist, kind="stable")
                    self.distance[key] = (dist[order], values[order])
                dist, values = self.distance[key]
                target = np.linalg.norm(self.coords[a] - self.coords[b])
                j = int(dist.searchsorted(target))
                width = len(blocked) + 4
                indices = range(max(0, j - width), min(len(dist), j + width))
                pool = [
                    int(values[l])
                    for l in sorted(indices, key=lambda l: abs(dist[l] - target))
                ]
            neg = [x for x in pool if x not in blocked]
            if protocol == "hard_same_region":
                neg = rng.sample(neg, min(len(neg), 4))
            elif protocol == "hard_distance":
                neg = neg[:4]
            else:
                raise ValueError(protocol)
            if not neg:
                continue
            order = [b] + neg
            rng.shuffle(order)
            for c in order:
                chosen.append((a, c))
                group.append(len(queries))
                relations.append(r)
                positive.append(c == b)
            queries.append(i)
        return dict(
            pairs=torch.tensor(chosen, dtype=torch.long).reshape(-1, 2).T.contiguous(),
            group=torch.tensor(group, dtype=torch.long),
            relation=torch.tensor(relations, dtype=torch.long),
            positive=torch.tensor(positive, dtype=torch.bool),
            query=torch.tensor(queries, dtype=torch.long),
            seed=seed,
            attempted=len(ids),
        )
