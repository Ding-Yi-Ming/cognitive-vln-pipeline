"""Compare candidate stops at the first physical fork on their proposed walks.

The independent evidence comes from language encoder tokens and raw map
descriptions. No teacher route, goal, path alignment, route length or label is
available to the scorer. The graph is directed.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from keypoint_layers import Block, mlp


@dataclass
class Sites:
    descriptions: torch.Tensor
    rooms: np.ndarray
    adjacent: np.ndarray


def site_table(memory, nearby):
    """Gather room names and the objects approachable from the local neighbourhood."""
    index = memory.index
    if hasattr(index, "_endpoint_sites"):
        return index._endpoint_sites
    with torch.autocast(nearby.device.type, enabled=False):
        text = memory.descriptions.float()
        membership = memory.members[memory.rows].float()
        room = membership @ text[memory.regions] / membership.sum(1, True).clamp_min(1)
        # Semantic edges go from object instances to physical approach sites.
        objects, points = memory.links[:, memory.link_features[:, -1].bool()]
        sums = text.new_zeros(text.shape).index_add_(0, points, text[objects])
        votes = text.new_zeros(len(text)).index_add_(0, points, text.new_ones(len(points)))
        landmarks = (nearby @ sums[memory.rows]) / (nearby @ votes[memory.rows])[:, None].clamp_min(1)
        descriptions = torch.cat((room, landmarks), -1).bfloat16()
    regions = {row: j for j, row in enumerate(memory.regions.tolist())}
    adjacent = np.zeros((len(regions), len(regions)), dtype=bool)
    for a, b in memory.passages.T.tolist():
        adjacent[regions[a], regions[b]] = True
        adjacent[regions[b], regions[a]] = True
    rooms = membership.bool().cpu().numpy()
    index._endpoint_sites = Sites(descriptions, rooms, adjacent)
    return index._endpoint_sites


def contrasting_stops(index, sites, anchor):
    """Propose an earlier stop, a continuation and a competing connected room.

    The anchor is the generator's own plan. No target is used, so any of these
    can turn out to be a hit, even when the anchor itself failed.
    """
    if not anchor.complete:
        return [None] * 3
    route = anchor.route
    graph, end = index.graph, route[-1]
    before, after, adjacent = None, None, None
    travelled = 0.
    for t in range(len(route)-2, -1, -1):
        travelled += graph.edge(route[t], route[t+1]).length
        if travelled >= 3.1:
            before = tuple(route[1:t+1])
            break
    dist = index.tree(end)[0]
    delta = graph.xyz[index.rows] - graph.xyz[end]
    forward = next((graph.xyz[end] - graph.xyz[u] for u in reversed(route[:-1])
                    if np.linalg.norm(graph.xyz[end] - graph.xyz[u]) >= 1.), None)
    if forward is not None:
        axis = forward / np.linalg.norm(forward)
        # Continue in the arrival direction, rejecting turns back through the prefix.
        depth = delta @ axis
        legal = (dist >= 3.1) & (dist <= 6.) & (depth >= 1.5)
        if legal.any():
            error = np.linalg.norm(delta - 3.5 * axis, axis=1)
            target = int(index.rows[np.where(legal, error, np.inf).argmin()])
            after = (*anchor.points, target)
    current = sites.rooms[index.column[end]]
    if current.any():
        linked = sites.adjacent[current].any(0) & ~current
        if linked.any():
            legal = (sites.rooms[:, linked].any(1) & ~sites.rooms[:, current].any(1)
                     & (dist >= 2.) & (dist <= 10.))
            if legal.any():
                target = int(index.rows[np.where(legal, np.abs(dist-4.), np.inf).argmin()])
                adjacent = (*anchor.points, target)
    return [before, after, adjacent]


def forks(index, groups, starts):
    """Describe every pair in the frame of its last shared node.

    Canonicalize repeated endpoints independently of proposal order. The same
    physical end receives the same evidence, even if multiple plans reach it.
    """
    n, k = len(groups), len(groups[0])
    split = np.zeros((n, k, k), dtype=np.int64)
    motion = np.zeros((n, k, k, 8), dtype=np.float32)
    unique = np.zeros((n, k), dtype=bool)
    xyz = index.graph.xyz
    turns = Rotation.from_quat([s.rotation for s in starts]).as_matrix()
    for i, (group, start) in enumerate(zip(groups, starts, strict=True)):
        locations, routes = {}, {}
        for j, q in enumerate(group):
            if q.route[0] != start.node:
                raise ValueError("Candidate belongs to another departure")
            if q.complete:
                end = q.route[-1]
                locations.setdefault(end, []).append(j)
                routes[end] = min(routes.get(end, q.route), q.route)
        for cols in locations.values():
            unique[i, cols[0]] = True
        for u, v in combinations(locations, 2):
            a, b = routes[u], routes[v]
            t = next((j for j, (y, z) in enumerate(zip(a, b)) if y != z), min(len(a), len(b)))
            joint = a[t-1]
            heading = xyz[joint] - xyz[a[t-2]] if t >= 2 else -turns[i, :, 2]
            dx, dz = heading[0], heading[2]
            length = max((dx*dx + dz*dz)**.5, 1.e-6)
            dx, dz = dx / length, dz / length

            def direction(node):
                x, y, z = xyz[node] - xyz[joint]
                # A zero outgoing direction represents stopping at the fork.
                scale = (x*x + z*z + y*y)**.5
                denom = max(scale, 1.e-6)
                return ((dx*x+dz*z)/denom, (dx*z-dz*x)/denom, y/denom, float(scale == 0.))

            for x, y, path in ((u, v, a), (v, u, b)):
                values = direction(path[min(t, len(path)-1)]) + direction(path[-1])
                for j in locations[x]:
                    for l in locations[y]:
                        split[i, j, l] = index.column[joint]
                        motion[i, j, l] = values
    return split, motion, unique


class EndpointCritic(nn.Module):
    """Compare grounded endpoints with an antisymmetric preference at each fork."""

    def __init__(self, model, width):
        super().__init__()
        d, h, p = model["hidden_dim"], model["attention_heads"], model["dropout"]
        text = model["text_dim"]
        self.words = nn.Sequential(nn.LayerNorm(text), nn.Linear(text, d))
        self.site = nn.Sequential(nn.LayerNorm(2*text), nn.Linear(2*text, d))
        self.ground = Block(d, h, p)
        self.turn = mlp(8, d//2, d)
        self.compare = Block(d, h, p)
        self.predict = nn.Sequential(nn.LayerNorm(d), mlp(d, width, 1, p))
        nn.init.zeros_(self.predict[-1][-1].weight)
        nn.init.zeros_(self.predict[-1][-1].bias)

    @staticmethod
    def inputs(state, groups, nearby, starts):
        from keypoint_ranking import endpoint_ids

        ids = endpoint_ids(state, groups)
        sites = site_table(state.map_memory, nearby)
        split, motion, unique = forks(state.index, groups, starts)
        to_device = lambda a: torch.as_tensor(a).to(ids.device, non_blocking=True)
        words = getattr(state, "joint_words", None)
        if words is None:
            words = pad_sequence([s.words for s in starts], batch_first=True).to(ids.device, non_blocking=True)
        sizes = to_device([len(s.words) for s in starts])
        visible = torch.arange(words.size(1), device=ids.device)[None] < sizes[:, None]
        mass = (state.destination.float().softmax(-1)[:, None] * nearby[ids]).sum(-1)
        return (ids, words, visible, sites.descriptions, to_device(split),
                to_device(motion), to_device(unique), mass)

    def forward(self, ids, words, visible, sites, split, motion, unique, mass, *, natural=None):
        task = self.words(words.float())
        # Shared map projection. Endpoints and branch nodes read the original
        # instruction independently of the generator's joint hidden state.
        table = self.site(sites.float())
        ends = self.ground(table[ids], task, visible[:, None])
        action = ends[:, :, None] + self.turn(motion)
        pair = table[split] + (action - action.transpose(1, 2))
        read = self.compare(pair.flatten(1, 2), task, visible[:, None])
        raw = self.predict(read).view_as(split).float()
        delta = raw - raw.transpose(1, 2)
        different = ids[:, :, None] != ids[:, None, :]
        valid = unique[:, None, :] & different
        # Only a relative preference can change the untrained coverage order.
        base = torch.logit(.01 + .98 * mass)

        def scores(k):
            keep = valid[:, :k, :k]
            vote = (delta[:, :k, :k] * keep).sum(-1) / keep.sum(-1).clamp_min(1)
            return base[:, :k] + vote

        full = scores(ids.size(1))
        return full if natural is None else (full, scores(natural))
