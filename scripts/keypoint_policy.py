"""Plan ordered subgoals over the native semantic map and execute the first one."""

from dataclasses import dataclass
from itertools import accumulate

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
class PlanMemory:
    """Predictions indexed by physical point, with one row per live trajectory."""

    goal: torch.Tensor
    next_point: torch.Tensor

    def select(self, keep):
        return PlanMemory(self.goal[keep], self.next_point[keep])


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
    memory: PlanMemory = None

    def scores(self, origin, horizon, *, width=None):
        scores = selected_point_logits(
            self.queries, self.keys, self.reachable, self.encoded.memory.rows,
            self.current, origin, horizon, width=width,
        )
        # The plan lattice and the executor must train/use the same first action.
        return torch.where(horizon[:, None] == 0, self.points[origin], scores)


class PlanUpdate(nn.Module):
    """Decide how much prior evidence to retain for the goal and next move."""

    def __init__(self, d):
        super().__init__()
        self.context = nn.Linear(d, 2)
        self.evidence = nn.Parameter(torch.zeros(2, 3))
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)

    def blend(self, fresh, previous, valid, context, kind):
        previous = previous.masked_fill(~valid, 0)
        mass = previous.sum(1, keepdim=True)
        prior = previous / mass.clamp_min(1e-12)
        evidence = torch.stack([
            fresh.amax(1), prior.amax(1), torch.minimum(fresh, prior).sum(1)
        ], dim=1)
        gate = (context[:, kind] + (self.evidence[kind] * evidence).sum(1)).sigmoid()
        # Lost mass includes a consumed waypoint, an unreachable point, or a
        # previous plan that probably ended after the first move.
        return torch.lerp(fresh, prior, gate[:, None] * mass.clamp(max=1))

    def goals(self, fresh, valid, context, sizes, memory):
        if memory is not None:
            if sizes is not None or memory.goal.shape != fresh.shape:
                raise ValueError("Plan memory does not match active trajectories")
            return self.blend(fresh, memory.goal, valid, context, 0)
        if sizes is None:
            return fresh
        # Full training segments are contiguous by episode. Work in rounds
        # across episodes so gradients flow through earlier predictions only.
        offsets = list(accumulate(sizes, initial=0))[:-1]
        rounds = [[start + t for start, n in zip(offsets, sizes, strict=True) if n > t]
                  for t in range(1, max(sizes))]
        indices = torch.tensor([i for group in rounds for i in group], device=fresh.device)
        result = fresh
        for idx in indices.split(list(map(len, rounds))):
            updated = self.blend(fresh[idx], result[idx - 1], valid[idx], context[idx], 0)
            result = result.index_copy(0, idx, updated)
        return result

    def moves(self, logits, forecast, episode, context, memory):
        if memory is None:
            prior = torch.cat([torch.zeros_like(forecast[:1]), forecast[:-1]])
            starts = torch.cat([episode.new_ones(1, dtype=torch.bool), episode[1:] != episode[:-1]])
            prior = prior.masked_fill(starts[:, None], 0)
        else:
            prior = memory.next_point
        valid = logits.isfinite()
        fresh = logits.masked_fill(~valid.any(1, keepdim=True), 0).softmax(1)
        revised = self.blend(fresh, prior, valid, context, 1)
        return revised.clamp_min(1e-38).log().masked_fill(~valid, -torch.inf)


def selected_point_logits(queries, keys, reachable, rows, current, origin, horizon, *, width=None):
    if not origin.numel():
        return queries.new_empty((0, keys.size(1))).float()
    if width is None:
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


class DestinationEvidence(nn.Module):
    """Keep destination hypotheses separate at exits of the physical graph.

    Each waypoint sees evidence at that point and the total evidence behind
    its first edge. The full plan can still take a detour or revisit a point.
    """

    def __init__(self, h, heads):
        super().__init__()
        width = h // heads
        self.value = nn.Linear(h, width, bias=False)
        self.project = nn.Linear(2 * (width + 1), h, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, keys, belief, departure):
        value = self.value(keys)
        # Accumulate in fp32. Unreachable points have exactly zero mass.
        mass = belief.float().unsqueeze(-1)
        point = torch.cat((mass, mass * value.float()), dim=-1)
        # Floating-point atomic sums varied across identical CUDA replays.
        # Histogram integers, then sum each exit in physical point order.
        sizes = torch.zeros_like(departure).scatter_add_(1, departure, torch.ones_like(departure))
        order = departure.argsort(dim=1, stable=True)
        grouped = point.gather(1, order.unsqueeze(-1).expand_as(point))
        # The histogram partitions every row by construction.
        by_exit = torch.segment_reduce(grouped, "sum", lengths=sizes, axis=1, unsafe=True)
        edge = by_exit.gather(1, departure.unsqueeze(-1).expand_as(point))
        evidence = torch.cat((point, edge), dim=-1)
        return keys + self.project(evidence).to(keys.dtype)


class PointDescriptions(nn.Module):
    """Expose native landmark and region labels to the shared point scorer.

    Pool once per encoded map, before the instruction attends to the points.
    No reference endpoints or new traversable edges enter the map.
    """

    def __init__(self, width, out):
        super().__init__()
        # Exactly preserve the loaded policy until the first optimizer update.
        self.weight = nn.Parameter(torch.zeros(out, 2 * width))

    def forward(self, m, words):
        labels = F.layer_norm(words.float(), (words.size(-1),))
        # Incoming edges are contiguous. Only the object -> approach geometry
        # links carry an object description, never ordinary decision edges.
        source = m.links[0]
        flag = m.link_features[:, -1:].float()
        messages = torch.cat((labels[source] * flag, flag), 1)
        sums = torch.segment_reduce(messages, "sum", lengths=m.link_counts)[m.rows]
        objects = sums[:, :-1] / sums[:, -1:].clamp_min(1)
        inside = m.members[m.rows].float()
        rooms = (inside @ labels[m.regions]) / inside.sum(1, keepdim=True).clamp_min(1)
        return F.linear(torch.cat((objects, rooms), 1), self.weight)


class RollingNavigation(nn.Module):
    """Fresh navigation decoder; its only map inputs come from the shared encoder."""

    def __init__(self, model, budget, *, point_descriptions=False):
        super().__init__()
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.budget = budget
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.descriptions = PointDescriptions(d, h) if point_descriptions else None
        self.geometry = mlp(POINT_FEATURES + PATH_FEATURES, h, h, 0.0)
        self.grounding = PointGrounding(d, h, model["attention_heads"], p)
        self.destination = nn.Linear(d, h)
        self.belief = nn.Softmax(dim=1)
        self.goal_geometry = mlp(7, d, d, p)
        self.fusion = nn.Sequential(nn.LayerNorm(4 * d), mlp(4 * d, d, d, p))
        self.plan = Itinerary(d, h, model["attention_heads"], p, self.budget)
        self.query = nn.Linear(h, h)
        self.stop = mlp(d + h, h, 1, p)
        self.update_plan = PlanUpdate(d)
        self.evidence = DestinationEvidence(h, model["attention_heads"])

    def groups(self):
        pointer = (self.key, self.query, self.geometry, self.grounding)
        if self.descriptions is not None:
            pointer += (self.descriptions,)
        return {
            "pointer": pointer,
            "goal": (self.destination, self.goal_geometry, self.fusion, self.evidence),
            "plan": (self.plan, self.update_plan),
            "stop": (self.stop,),
        }

    def forward(self, encoded, x, task, z, current, history, memory=None):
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
        gate = self.update_plan.context(F.layer_norm(z, (z.size(-1),))).float()
        sizes = None
        if len(z) != len(x["words"]):
            sizes = x["episode_sizes"]
        belief = self.update_plan.goals(self.belief(goal), reachable, gate, sizes, memory)
        goal = belief.clamp_min(1e-38).log().masked_fill(~reachable, -torch.inf)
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
        keys = self.evidence(keys, belief, x["departure"])
        steps, length = self.plan(
            state, task[1], task[2], keys, reachable, self.budget - x["edges"]
        )
        queries = self.query(steps)
        logits = point_logits(queries[:, :2], keys, reachable, m.rows, current)
        forecast = torch.zeros_like(goal)
        if self.budget > 1:
            # Soft survival, independent of the demonstrated length or next point.
            forecast = logits[:, 1].softmax(1) * length.softmax(1)[:, 1:].sum(1, keepdim=True)
        points = self.update_plan.moves(logits[:, 0], forecast, x["episode"], gate, memory)
        stop = self.stop(torch.cat([state, steps[:, 0]], -1)).squeeze(-1).float()
        return Prediction(encoded, points, current, history, goal, length, stop,
                          queries, keys, reachable, PlanMemory(belief, forecast))


class KeypointPolicy(nn.Module):
    def __init__(self, c):
        super().__init__()
        model = c["model"]
        d, p = model["hidden_dim"], model["dropout"]
        self.raw = c.get("map_architecture", {}).get("type") == "raw_graph"
        if not self.raw:
            from cognitive_vln.map_policy.joint import SemanticGraph

            self.maps = MapAdapters(d, p)
            self.semantic = SemanticGraph(d, model["semantic_dim"], p)
        self.history = History(model, c["history"])
        self.reader = Reader(model)
        self.navigation = RollingNavigation(
            model, c["policy"]["edge_budget"],
            point_descriptions=c["policy"].get("point_descriptions", False),
        )
        training = c.get("training", {})
        self.initial_goal_share = training.get("initial_goal_share", 0.)
        self.compare_routes = training.get("compare_routes", False)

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
            **({} if self.raw else {"map": (self.maps, self.semantic)}),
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
        if self.raw:
            labels = self.reader.language.adapter(m.descriptions.float())
        else:
            m, labels = self.semantic(self.maps(m), self.reader.language.adapter)
        points = self.navigation.key(m.local[m.rows])
        if self.navigation.descriptions is not None:
            points = points + self.navigation.descriptions(m, labels)
        return Encoded(m, points)

    def forward(self, encoded, x, previous=None, memory=None):
        m = encoded.memory
        prefix, history = self.history(x, m, previous)
        idx = x["episode"], x["step"]
        current = x["anchors"][idx]
        task = self.reader.ask(
            prefix[idx], x["rotation"], x["words"], x["mask"], x["episode"]
        )
        # All map nodes participate in every interaction round, including geometry.
        z, _ = self.reader(m, task, x["position"], x["rotation"])
        return self.navigation(encoded, x, task, z[:, 0], current, history, memory)
