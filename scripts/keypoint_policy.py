"""Plan ordered subgoals over the native semantic map and execute the first one."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from cognitive_vln.map_policy.history import History
from cognitive_vln.map_policy.reader import MapAdapters, Reader, mlp


@dataclass
class Encoded:
    memory: object
    directory: object
    regions: torch.Tensor
    centers: torch.Tensor
    points: torch.Tensor


@dataclass
class Prediction:
    encoded: Encoded
    state: torch.Tensor
    current: torch.Tensor
    history: torch.Tensor
    goal: torch.Tensor
    region: torch.Tensor
    length: torch.Tensor
    stop: torch.Tensor


def masked_logprob(logits, mask):
    values = logits.float().masked_fill(~mask, -torch.inf)
    return (
        values.masked_fill(~mask.any(-1, keepdim=True), 0)
        .log_softmax(-1)
        .masked_fill(~mask, -torch.inf)
    )


def segment_logprob(values, lengths, group):
    """One softmax per variable-sized region, regardless of point count."""
    values = values.float()
    peak = torch.segment_reduce(values.detach(), "max", lengths=lengths)
    centered = values - peak[group]
    norm = torch.segment_reduce(centered.exp(), "sum", lengths=lengths)
    return centered - norm.log()[group]


def spatial(delta, visits):
    delta = delta.float()
    dist = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        [
            delta / (1 + dist),
            F.normalize(delta, dim=-1),
            dist.log1p(),
            (-dist).exp(),
            visits[..., None].float().log1p(),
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

    def forward(self, state, words, mask, keys, sizes, remaining):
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
        prior = (self.read(q) @ keys.transpose(1, 2)).float() / (keys.size(-1) ** 0.5)
        distribution = masked_logprob(
            prior + sizes.float().clamp_min(1).log()[:, None], sizes[:, None] > 0
        ).exp()
        planned = distribution @ keys
        # Future landmarks and order influence the first pointer, even at inference.
        future = self.feedback(torch.cat([q, planned], -1))[:, 1:]
        weight = survival[:, 1:, None]
        context = (future * weight).sum(1) / weight.sum(1).clamp_min(1)
        result = self.out(q + planned + context[:, None])
        return result, length


class KeypointPolicy(nn.Module):
    def __init__(self, c):
        super().__init__()
        from cognitive_vln.map_policy.joint import SemanticGraph

        model = c["model"]
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.budget = c["policy"]["edge_budget"]
        self.maps = MapAdapters(d, p)
        self.semantic = SemanticGraph(d, h, p)
        self.history = History(model, c["history"])
        self.reader = Reader(model)
        self.pool = nn.Sequential(nn.LayerNorm(2 * d), mlp(2 * d, d, d, p))
        self.weight = nn.Linear(d, 1)
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.geometry = mlp(9, h, h, 0.0)
        self.destination = nn.Linear(d, h)
        self.fusion = nn.Sequential(nn.LayerNorm(3 * d), mlp(3 * d, d, d, p))
        self.plan = Itinerary(d, h, model["attention_heads"], p, self.budget)
        self.query = nn.Linear(h, h)
        self.stop = mlp(d + h, h, 1, p)

    def groups(self):
        r = self.reader
        return {
            "language": (r.language,),
            "map": (self.maps, self.semantic),
            "history": (self.history,),
            "query": (r.pose, r.query, r.kind_embedding, r.approach, r.fuse, r.norm),
            **{f"round_{i}": (layer,) for i, layer in enumerate(r.rounds, 1)},
            "directory": (self.pool, self.weight),
            "pointer": (self.key, self.query, self.geometry),
            "goal": (self.destination, self.fusion),
            "plan": (self.plan,),
            "stop": (self.stop,),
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
        nodes = m.local[m.rows]
        labels = torch.arange(len(m.sizes), device=nodes.device).repeat_interleave(
            m.sizes, output_size=len(m.rows)
        )
        w = segment_logprob(self.weight(nodes).squeeze(-1), m.sizes, labels).exp()
        pooled = torch.segment_reduce(w[:, None] * nodes, "sum", lengths=m.sizes)
        region = m.local[m.regions]
        # One extra entry is reserved only for maps containing unassigned geometry.
        n = len(region)
        extra = int(m.index.owner[0] == -1)
        owner = m.owner.remainder(n + 1)
        base = F.pad(region, (0, 0, 0, extra))
        fused = pooled + self.pool(torch.cat([pooled, base[owner]], -1))
        content = base.index_add(0, owner, fused)
        centers = torch.segment_reduce(m.xyz[m.rows], "mean", lengths=m.sizes)
        xyz = F.pad(m.xyz[m.regions], (0, 0, 0, extra)).index_copy(0, owner, centers)
        valid = F.pad(m.valid[m.regions], (0, extra)).index_fill(0, owner, True)
        linked = torch.zeros(len(m.ids), device=xyz.device)
        linked[m.links[1, m.link_features[:, -1].bool()]] = 1
        near = torch.segment_reduce(linked[m.rows], "max", lengths=m.sizes)
        approach = near.new_zeros(len(content)).index_copy(0, owner, near)
        directory = SimpleNamespace(
            ids=range(len(content)),
            local=content,
            kind=F.pad(m.kind[m.regions], (0, extra)),
            approach=approach,
            topology=m.topology,
            regions=torch.arange(n, device=xyz.device),
            xyz=xyz,
            valid=valid,
        )
        return Encoded(m, directory, content[owner], centers, self.key(nodes))

    def forward(self, encoded, x, previous=None):
        m = encoded.memory
        prefix, history = self.history(x, m, previous)
        idx = x["episode"], x["step"]
        current = x["anchors"][idx]
        task = self.reader.ask(
            prefix[idx], x["rotation"], x["words"], x["mask"], x["episode"]
        )
        z, _ = self.reader(encoded.directory, task, x["position"], x["rotation"])
        z = z[:, 0]
        delta = (encoded.centers[None] - x["position"][:, None]) @ x["rotation"]
        keys = self.key(encoded.regions) + self.geometry(
            spatial(delta, x["region_visits"])
        )
        scale = keys.size(-1) ** 0.5
        counts = x["counts"]
        goal = (self.destination(z)[:, None] * keys).sum(
            -1
        ).float() / scale + counts.float().log()
        context = goal.softmax(1) @ encoded.regions
        state = z + self.fusion(torch.cat([z, m.local[current], context], -1))
        steps, length = self.plan(
            state, task[1], task[2], keys, counts, self.budget - x["edges"]
        )
        queries = self.query(steps)
        logits = (queries @ keys.transpose(1, 2)).float() / scale
        # Only the immediately executed action must exclude the current position.
        sizes = counts[:, None].expand_as(logits).clone()
        sizes[:, 0].scatter_add_(
            1, x["current_region"][:, None], -torch.ones_like(counts[:, :1])
        )
        region = masked_logprob(logits + sizes.float().clamp_min(1).log(), sizes > 0)
        stop = self.stop(torch.cat([state, steps[:, 0]], -1)).squeeze(-1).float()
        return Prediction(
            encoded, queries, current, history, goal, region, length, stop
        )

    def points(self, y, x, query, step, region):
        """Batch complete ragged regions. No all-pairs path scoring or truncation."""
        m = y.encoded.memory
        lengths = m.sizes[region]
        total = int(lengths.sum())
        group = torch.arange(len(region), device=query.device).repeat_interleave(
            lengths, output_size=total
        )
        offsets = m.offsets[region] - lengths.cumsum(0) + lengths
        packed = offsets[group] + torch.arange(total, device=query.device)
        row = m.rows[packed]
        q = query[group]
        delta = m.xyz[row] - x["position"][q]
        local = torch.bmm(delta[:, None], x["rotation"][q])[:, 0]
        features = spatial(local, x["visits"][q, row])
        keys = y.encoded.points[packed] + self.geometry(features)
        scores = (y.state[query, step][group] * keys).sum(-1).float() / (
            keys.size(-1) ** 0.5
        )
        valid = x["components"][q, m.component[packed]]
        valid = valid & ((step[group] > 0) | (row != y.current[q]))
        conditional = segment_logprob(
            scores.masked_fill(~valid, -torch.inf), lengths, group
        )
        return conditional + y.region[query, step, region][group], row, lengths, group
