import random
from collections import defaultdict
import numpy as np
import torch


class Pools:
    def __init__(self, g):
        self.kinds = g["kind"].tolist()
        self.edges, self.rel = g["edge"].T.tolist(), g["rel"].tolist()
        self.coords = g["coordinates"].numpy()
        self.valid = g["valid"][:, :3].all(1).numpy()
        self.pool, self.known = defaultdict(list), defaultdict(set)
        for i, k in enumerate(self.kinds):
            self.pool[k].append(i)
        for (a, b), r in zip(self.edges, self.rel):
            self.known[a, r].add(b)
        self.distance = {}

    def distance_candidates(self, ids, seed):
        rng = random.Random(seed)
        chosen, group, positive, relations, queries = [], [], [], [], []
        for i in ids.tolist():
            a, b = self.edges[i]
            r, kind = self.rel[i], self.kinds[b]
            blocked = self.known[a, r] | {a}
            pool = self.pool[kind]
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
            neg = [x for x in pool if x not in blocked][:4]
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
