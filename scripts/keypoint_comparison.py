"""Compare candidate stops at the first physical fork on their proposed walks.

The endpoint evidence can include the planner's instruction-conditioned map
read. No teacher route, goal, alignment label or path score is an input.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F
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
    # These immutable features may first be built during an inference probe
    # and later become inputs of the trainable site projection.
    with torch.inference_mode(False), torch.no_grad(), torch.autocast(nearby.device.type, enabled=False):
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
    """Compute all ordered comparisons at the last common physical node.

    Repeated stops use their lexicographically first route. Repeated wordings
    with the same proposal list and pose share only the geometry, never scores.
    """
    k = len(groups[0])
    seen, rows, order = {}, [], []
    for group, start in zip(groups, starts, strict=True):
        key = id(group), start.node, tuple(start.rotation)
        if key not in seen:
            seen[key] = len(rows)
            rows.append((group, start))
        order.append(seen[key])
    n = len(rows)
    width = max(len(q.route) for g, _ in rows for q in g)
    paths = np.full((n, k, width), -1, dtype=np.int64)
    ends = np.full((n, k), -1, dtype=np.int64)
    unique = np.zeros((n, k), dtype=bool)
    for i, (group, start) in enumerate(rows):
        routes = {}
        for j, q in enumerate(group):
            if q.route[0] != start.node:
                raise ValueError("Candidate belongs to another departure")
            if q.complete:
                end = q.route[-1]
                ends[i, j] = end
                unique[i, j] = end not in routes
                routes[end] = min(routes.get(end, q.route), q.route)
        for j, end in enumerate(ends[i]):
            if end >= 0:
                path = routes[end]
                paths[i, j, :len(path)] = path
    split = np.zeros((n, k, k), dtype=np.int64)
    motion = np.zeros((n, k, k, 8), dtype=np.float32)
    a, b = ends[:, :, None], ends[:, None, :]
    i, j, l = np.nonzero((a >= 0) & (b >= 0) & (a != b))
    if len(i):
        # -1 padding makes a stop at a fork differ from continuing through it.
        # Distinct ends guarantee at least one difference after the common start.
        t = (paths[i, j] != paths[i, l]).argmax(1)
        joint = paths[i, j, t-1]
        xyz = np.asarray(index.graph.xyz)
        origin = xyz[joint]
        turns = Rotation.from_quat([s.rotation for _, s in rows]).as_matrix()
        heading = origin - xyz[paths[i, j, np.maximum(t-2, 0)]]
        dx, dz = heading[:, 0], heading[:, 2]
        def roots(squared):
            # Match NumPy scalar power used by the recorded fork features.
            # Vector sqrt can differ by one float32 ULP before BF16 projection.
            return np.fromiter((v**.5 for v in squared), squared.dtype, len(squared))

        length = np.maximum(roots(dx*dx + dz*dz), 1.e-6)
        dx, dz = dx / length, dz / length
        start = t == 1
        initial = -turns[i[start], :, 2]
        x0, z0 = initial[:, 0], initial[:, 2]
        d0 = np.maximum(roots(x0*x0 + z0*z0), 1.e-6)
        x0, z0 = x0/d0, z0/d0

        def direction(nodes):
            x, y, z = (xyz[nodes] - origin).T
            scale = roots(x*x + z*z + y*y)
            denom = np.maximum(scale, 1.e-6)
            front = (dx*x+dz*z)/denom
            side = (dx*z-dz*x)/denom
            # Initial headings come from float64 quaternions. Other headings
            # retain the precision of the original coordinates.
            front[start] = (x0*x[start]+z0*z[start])/denom[start]
            side[start] = (x0*z[start]-z0*x[start])/denom[start]
            return front, side, y/denom, scale == 0.

        nxt = paths[i, j, t]
        values = direction(np.where(nxt < 0, joint, nxt)) + direction(ends[i, j])
        split[i, j, l] = np.fromiter(map(index.column.__getitem__, joint), np.int64, len(i))
        motion[i, j, l] = np.stack(values, axis=-1)
    if len(order) == n:
        return split, motion, unique
    return split[order], motion[order], unique[order]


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

    def connect_reader(self):
        """Open a path from the existing map reader without changing its initial scores."""
        if hasattr(self, "reader_delta"):
            raise ValueError("Map reader is already connected")
        ref = self.site[1].weight
        d = ref.size(0)
        self.reader_delta = nn.Linear(d, d, bias=False, device=ref.device, dtype=ref.dtype)
        nn.init.zeros_(self.reader_delta.weight)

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
        features = (ids, words, visible, sites.descriptions, to_device(split),
                    to_device(motion), to_device(unique), mass)
        if hasattr(state, "ranking_nodes"):
            # Rows correspond to the recipient instruction, even for another
            # wording's proposals. IDs are columns of the physical point table.
            rows = torch.arange(len(starts), device=ids.device)
            return (*features, state.ranking_nodes[rows[:, None], ids])
        return features

    @staticmethod
    def coverage_logits(mass):
        """Original score before the learned pairwise vote."""
        return torch.logit(.01 + .98 * mass)

    def forward(self, ids, words, visible, sites, split, motion, unique, mass, nodes=None,
                *, natural=None, grounded=False):
        task = self.words(words.float())
        # Shared map projection. Endpoints and branch nodes read the original
        # instruction independently of the generator's joint hidden state.
        table = self.site(sites.float())
        ends = self.ground(table[ids], task, visible[:, None])
        if hasattr(self, "reader_delta") != (nodes is not None):
            raise ValueError("Endpoint critic and map reader inputs disagree")
        if nodes is not None:
            if nodes.shape != ends.shape:
                raise ValueError("Expected one map read per instruction and candidate")
            # Reuse the same antisymmetric fork comparison. Common offsets
            # cancel between alternatives, and a repeated stop cannot vote twice.
            ends = ends + self.reader_delta(F.layer_norm(nodes.float(), (nodes.size(-1),)))
        action = ends[:, :, None] + self.turn(motion)
        pair = table[split] + (action - action.transpose(1, 2))
        read = self.compare(pair.flatten(1, 2), task, visible[:, None])
        raw = self.predict(read).view_as(split).float()
        delta = raw - raw.transpose(1, 2)
        different = ids[:, :, None] != ids[:, None, :]
        valid = unique[:, None, :] & different
        # Only a relative preference can change the untrained coverage order.
        base = self.coverage_logits(mass)

        def scores(k):
            keep = valid[:, :k, :k]
            vote = (delta[:, :k, :k] * keep).sum(-1) / keep.sum(-1).clamp_min(1)
            return base[:, :k] + vote

        full = scores(ids.size(1))
        if grounded:
            if natural is not None:
                raise ValueError("Review one unaugmented set at a time")
            return full, ends
        return full if natural is None else (full, scores(natural))
