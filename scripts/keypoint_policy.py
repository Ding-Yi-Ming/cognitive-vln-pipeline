"""Plan ordered subgoals over the native semantic map and execute the first one."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from cognitive_vln.map_policy.history import History
from cognitive_vln.map_policy.reader import MapAdapters, Reader, mlp


@dataclass
class Encoded:
    memory: object
    points: torch.Tensor


@dataclass
class Prediction:
    encoded: Encoded
    points: torch.Tensor
    current: torch.Tensor
    history: torch.Tensor
    goal: torch.Tensor
    length: torch.Tensor
    stop: torch.Tensor
    queries: torch.Tensor
    keys: torch.Tensor
    reachable: torch.Tensor

    def scores(self, origin, horizon):
        return selected_point_logits(
            self.queries, self.keys, self.reachable, self.encoded.memory.rows,
            self.current, origin, horizon,
        )


def selected_point_logits(queries, keys, reachable, rows, current, origin, horizon):
    if not origin.numel():
        return queries.new_empty((0, keys.size(1))).float()
    width = int(horizon.max()) + 1
    logits = (queries[:, :width] @ keys.transpose(1, 2))[origin, horizon].float() / (keys.size(-1) ** 0.5)
    valid = reachable[origin] & (
        (horizon[:, None] != 0) | (rows[None] != current[origin, None])
    )
    return logits.masked_fill(~valid, -torch.inf)


def point_logits(queries, keys, reachable, rows, current):
    """One score per physical point. Only the next move cannot revisit itself."""
    logits = (queries @ keys.transpose(1, 2)).float() / (keys.size(-1) ** 0.5)
    logits.masked_fill_(~reachable[:, None], -torch.inf)
    logits[:, 0].masked_fill_(rows[None] == current[:, None], -torch.inf)
    return logits


POINT_FEATURES = 9
PATH_FEATURES = 8


def spatial(delta, x, xyz):
    """Describe each point and how the robot could reach it from here.

    All slots share the current pose. No predicted or demonstrated future pose
    participates in the map read. Subtract in world coordinates before
    rotating so short edges between distant points keep their direction.
    """
    delta = delta.float()
    dist = delta.norm(dim=-1, keepdim=True)
    first = xyz[x["departure"]] - x["position"][:, None]
    last = xyz[None] - xyz[x["predecessor"]]
    directions = torch.cat([first, last], dim=1) @ x["rotation"]
    outward, inward = F.normalize(directions.float(), dim=-1).chunk(2, dim=1)
    distance = x["geodesic"].masked_fill(~x["accessible"], 0)[..., None]
    travel = torch.cat([
        outward, inward, distance.log1p(), (distance - dist).clamp_min(0).log1p()
    ], -1).masked_fill(~x["accessible"][..., None], 0)
    return torch.cat(
        [
            delta / (1 + dist),
            F.normalize(delta, dim=-1),
            dist.log1p(),
            (-dist).exp(),
            x["visits"][..., None].float().log1p(),
            travel,
        ],
        -1,
    )


class Itinerary(nn.Module):
    """Parallel predictions of the remaining sequence, with future-to-first feedback.

    Length is inferred only from the current causal observation. The sole bound
    is the formal move budget, since every keypoint consumes at least one edge.
    """

    def __init__(self, d, h, heads, p, budget):
        super().__init__()
        self.length = nn.Linear(d, budget)
        self.initial = nn.Linear(d, h)
        self.order = mlp(2, h, h, p)
        self.rnn = nn.GRU(h, h, batch_first=True)
        self.words = nn.MultiheadAttention(
            h, heads, kdim=d, vdim=d, batch_first=True, dropout=p
        )
        self.norm = nn.LayerNorm(h)
        self.read = nn.Linear(h, h)
        self.feedback = mlp(2 * h, h, h, p)
        self.out = nn.LayerNorm(h)
        self.register_buffer("index", torch.arange(budget), persistent=False)

    def forward(self, state, words, mask, keys, reachable, remaining):
        length = self.length(state).float()
        length = length.masked_fill(
            self.index[None] >= remaining.clamp_min(1)[:, None], -torch.inf
        )
        # P(the i-th keypoint exists), conditional on GO. Never teacher force length.
        survival = length.softmax(1).flip(1).cumsum(1).flip(1)
        order = self.index.float().log1p().expand_as(survival)
        timeline = self.order(torch.stack([order, survival], -1))
        initial = self.initial(state)
        with torch.autocast(state.device.type, enabled=False):
            q, _ = self.rnn(timeline.float(), initial[None].float().contiguous())
        clauses, _ = self.words(
            q, words, words, key_padding_mask=~mask, need_weights=False
        )
        q = self.norm(q + clauses + initial[:, None])
        planned = F.scaled_dot_product_attention(
            self.read(q)[:, None],
            keys[:, None],
            keys[:, None],
            attn_mask=reachable[:, None, None, :],
        )[:, 0]
        # Future landmarks and order influence the first pointer, even at inference.
        future = self.feedback(torch.cat([q, planned], -1))[:, 1:]
        weight = survival[:, 1:, None]
        context = (future * weight).sum(1) / weight.sum(1).clamp_min(1)
        result = self.out(q + planned + context[:, None])
        return result, length


class PointGrounding(nn.Module):
    def __init__(self, d, h, heads, p):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.words = nn.MultiheadAttention(
            h, heads, kdim=d, vdim=d, batch_first=True, dropout=p
        )
        self.fuse = nn.Sequential(nn.LayerNorm(3 * h), mlp(3 * h, h, h, p))
        nn.init.zeros_(self.fuse[-1][-1].weight)
        nn.init.zeros_(self.fuse[-1][-1].bias)

    def forward(self, keys, words, mask):
        aligned, _ = self.words(
            self.norm(keys), words, words, key_padding_mask=~mask, need_weights=False
        )
        return keys + self.fuse(torch.cat([keys, aligned, keys * aligned], -1))


class RollingNavigation(nn.Module):
    """Fresh navigation decoder; its only map inputs come from the shared encoder."""

    def __init__(self, model, budget):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.budget = budget
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.geometry = mlp(POINT_FEATURES + PATH_FEATURES, h, h, 0.0)
        self.grounding = PointGrounding(d, h, model["attention_heads"], p)
        self.destination = nn.Linear(d, h)
        self.belief = nn.Softmax(dim=1)
        self.goal_geometry = mlp(7, d, d, p)
        self.fusion = nn.Sequential(nn.LayerNorm(4 * d), mlp(4 * d, d, d, p))
        self.plan = Itinerary(d, h, model["attention_heads"], p, self.budget)
        self.query = nn.Linear(h, h)
        self.stop = mlp(d + h, h, 1, p)

    def groups(self):
        return {
            "pointer": (self.key, self.query, self.geometry, self.grounding),
            "goal": (self.destination, self.goal_geometry, self.fusion),
            "plan": (self.plan,),
            "stop": (self.stop,),
        }

    def forward(self, encoded, x, task, z, current, history):
        m = encoded.memory
        xyz = m.xyz[m.rows]
        delta = (xyz[None] - x["position"][:, None]) @ x["rotation"]
        keys = encoded.points[None] + self.geometry(spatial(delta, x, xyz))
        keys = self.grounding(keys, task[1], task[2])
        reachable = x["accessible"]
        goal = (self.destination(z)[:, None] * keys).sum(-1).float() / (
            keys.size(-1) ** 0.5
        )
        goal = goal.masked_fill(~reachable, -torch.inf)
        belief = self.belief(goal)
        context = belief @ m.local[m.rows]
        distances = x["geodesic"].masked_fill(~reachable, 0)
        geometry = torch.cat([
            (belief[:, :, None] * delta).sum(1),
            (belief * delta.norm(dim=-1)).sum(1, keepdim=True),
            (belief * distances).sum(1, keepdim=True),
            belief.gather(1, torch.searchsorted(m.rows, current)[:, None]),
            -(belief * belief.clamp_min(1e-12).log()).sum(1, keepdim=True),
        ], -1)
        geometry = torch.cat([geometry[:, :3] / (1 + geometry[:, 3:4]),
                              geometry[:, 3:5].log1p(), geometry[:, 5:]], -1)
        state = z + self.fusion(torch.cat([
            z, m.local[current], context, self.goal_geometry(geometry),
        ], -1))
        steps, length = self.plan(
            state, task[1], task[2], keys, reachable, self.budget - x["edges"]
        )
        queries = self.query(steps)
        points = point_logits(queries[:, :1], keys, reachable, m.rows, current)[:, 0]
        stop = self.stop(torch.cat([state, steps[:, 0]], -1)).squeeze(-1).float()
        return Prediction(encoded, points, current, history, goal, length, stop,
                          queries, keys, reachable)


class KeypointPolicy(nn.Module):
    def __init__(self, c):
        super().__init__()
        from cognitive_vln.map_policy.joint import SemanticGraph

        model = c["model"]
        d, p = model["hidden_dim"], model["dropout"]
        self.maps = MapAdapters(d, p)
        self.semantic = SemanticGraph(d, model["semantic_dim"], p)
        self.history = History(model, c["history"])
        self.reader = Reader(model)
        self.navigation = RollingNavigation(model, c["policy"]["edge_budget"])

    def initialize_front(self, source):
        """Strictly import only the J2 modules upstream of the navigation decoder."""
        modules = {
            "maps": self.maps,
            "joint.map": self.semantic,
            "history": self.history,
            "reader": self.reader,
        }
        counts = {}
        for name, module in modules.items():
            prefix = name + "."
            tensors = {
                k[len(prefix) :]: v for k, v in source.items() if k.startswith(prefix)
            }
            module.load_state_dict(tensors, strict=True)
            counts[name] = sum(p.numel() for p in module.parameters())
        return counts

    def groups(self):
        r = self.reader
        return {
            "language": (r.language,),
            "map": (self.maps, self.semantic),
            "history": (self.history,),
            "query": (r.pose, r.query, r.kind_embedding, r.approach, r.fuse, r.norm),
            **{f"round_{i}": (layer,) for i, layer in enumerate(r.rounds, 1)},
            **self.navigation.groups(),
        }

    def parameter_counts(self):
        counts = {
            k: sum(p.numel() for module in group for p in module.parameters())
            for k, group in self.groups().items()
        }
        if sum(counts.values()) != sum(p.numel() for p in self.parameters()):
            raise ValueError("Incomplete policy parameter audit")
        return {"total": sum(counts.values()), "modules": counts}

    def encode(self, m):
        m, _ = self.semantic(self.maps(m), self.reader.language.adapter)
        return Encoded(m, self.navigation.key(m.local[m.rows]))

    def forward(self, encoded, x, previous=None):
        m = encoded.memory
        prefix, history = self.history(x, m, previous)
        idx = x["episode"], x["step"]
        current = x["anchors"][idx]
        task = self.reader.ask(
            prefix[idx], x["rotation"], x["words"], x["mask"], x["episode"]
        )
        # All map nodes participate in every interaction round, including geometry.
        z, _ = self.reader(m, task, x["position"], x["rotation"])
        return self.navigation(encoded, x, task, z[:, 0], current, history)
