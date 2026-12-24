"""Read the full map at departure and nearby evidence on later decisions."""

import math
from dataclasses import replace

import torch
from torch import nn

from ..static_map.data import KINDS
from .language import Language


def mlp(a, d, out, drop):
    return nn.Sequential(
        nn.Linear(a, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, out)
    )


def relative(xyz, position, rotation, valid):
    delta = (xyz - position[:, None]) @ rotation
    delta = delta.float() * valid[..., None]
    dist = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        [
            delta / (1 + dist),
            torch.log1p(dist),
            torch.exp(-dist),
            valid[..., None].expand(len(position), -1, -1),
        ],
        -1,
    ), dist[..., 0]


class MapAdapters(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(d), mlp(d, d, d, p))

    def forward(self, memory):
        return replace(
            memory,
            local=memory.local + self.adapter(memory.local),
            topology=memory.topology + self.adapter(memory.topology),
        )


class FullMapRead(nn.Module):
    """Share projections for the scene directory and per-decision neighborhoods."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.width = d // heads
        self.norm = nn.LayerNorm(d)
        self.node_norm = nn.LayerNorm(d)
        self.keys = nn.Linear(d, d)
        self.values = nn.Linear(d, d)
        self.spatial = mlp(6, 32, 16, 0.0)
        self.questions = nn.Linear(d, d + heads * 16)
        self.mix = nn.Linear(d + heads * 16, d)

    def forward(self, q, nodes, chunks):
        b, h, w = len(q), self.heads, self.width
        query = self.questions(self.norm(q)).view(b, h, w + 16)
        maximum = q.new_full((b, h, 1), -torch.inf, dtype=torch.float32)
        denom = torch.zeros_like(maximum)
        moment = maximum.new_zeros(b, h, w + 16)
        for sl, geo, valid in chunks:
            node = self.node_norm(nodes[sl])
            keys = self.keys(node).view(*node.shape[:-1], h, w)
            values = self.values(node).view(*node.shape[:-1], h, w)
            spatial = self.spatial(geo)
            raw = torch.einsum("...hd,...nhd->...hn", query[..., :w], keys)
            raw = raw + torch.einsum("bhd,bnd->bhn", query[..., w:], spatial)
            score = raw.float() / math.sqrt(w + 16)
            if valid is not None:
                score = score.masked_fill(~valid[:, None], -torch.inf)
            peak = torch.maximum(maximum, score.amax(-1, keepdim=True)).detach()
            rescale = (maximum - peak).exp()
            weights = (score - peak).exp()
            with torch.autocast(q.device.type, enabled=False):
                update = torch.cat(
                    [
                        torch.einsum("...hn,...nhd->...hd", weights, values.float()),
                        torch.einsum("bhn,bnd->bhd", weights, spatial.float()),
                    ],
                    -1,
                )
            moment = moment * rescale + update
            denom = denom * rescale + weights.sum(-1, keepdim=True)
            maximum = peak
        return self.mix((moment / denom).flatten(1))


class Interaction(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, h, p = m["hidden_dim"], m["attention_heads"], m["dropout"]
        self.lang_norm = nn.LayerNorm(d)
        self.language = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.full_map = FullMapRead(d, h)
        self.ffn = nn.Sequential(nn.LayerNorm(d), mlp(d, m["ffn_dim"], d, p))
        self.dropout = nn.Dropout(p)

    def forward(self, q, words, mask, nodes, chunks):
        language, _ = self.language(
            self.lang_norm(q)[:, None],
            words,
            words,
            key_padding_mask=~mask,
            need_weights=False,
        )
        q = q + self.dropout(language[:, 0])
        q = q + self.dropout(self.full_map(q, nodes, chunks))
        return q + self.dropout(self.ffn(q))


class Reader(nn.Module):
    def __init__(self, m, radius):
        super().__init__()
        d, p = m["hidden_dim"], m["dropout"]
        self.chunk = m["chunk"]
        self.radius = radius
        self.pose = mlp(9, 128, d, p)
        self.language = Language(m)
        self.query = mlp(3 * d, d, d, p)
        # Region content already has a node kind. The second record is topology.
        self.kind_embedding = nn.Embedding(len(KINDS) + 1, d)
        self.approach = nn.Linear(1, d, bias=False)
        self.rounds = nn.ModuleList(
            Interaction(m) for _ in range(m["interaction_rounds"])
        )
        self.fuse = mlp(d, m["output_ffn_dim"], d, p)
        self.norm = nn.LayerNorm(d)

    def nodes(self, m, ids):
        return (
            m.local[ids]
            + self.kind_embedding(m.kind[ids])
            + self.approach(m.approach[ids].float().unsqueeze(-1))
        )

    def directory(self, m, position, rotation):
        nodes = self.nodes(m, slice(None))
        # Append topology only for attention. Actions and graph distances always
        # use the original node indices, even when a scene has no region records.
        nodes = torch.cat([nodes, m.topology + self.kind_embedding.weight[-1]])
        xyz = torch.cat([m.xyz, m.xyz[m.regions]])
        valid = torch.cat([m.valid, m.valid[m.regions]])
        chunks = []
        for start in range(0, len(nodes), self.chunk):
            sl = slice(start, start + self.chunk)
            geo, _ = relative(xyz[sl], position, rotation, valid[sl])
            chunks.append((sl, geo, None))
        return nodes, chunks

    def neighborhood(self, m, x, rows):
        current = x["anchors"][x["episode"][rows], x["step"][rows]]
        objects = m.nearby[current]
        ids = torch.cat(
            [current[:, None], x["candidates"][rows], objects], 1
        ).clamp_min(0)
        with torch.autocast(m.xyz.device.type, enabled=False):
            geo, distance = relative(
                m.xyz[ids].float(),
                x["position"][rows].float(),
                x["rotation"][rows].float(),
                m.valid[ids],
            )
        # The current node always participates, including at a dead end.
        valid = torch.cat([x["valid"][rows], objects >= 0], 1)
        valid = valid & m.valid[ids[:, 1:]] & (distance[:, 1:] <= self.radius + 1e-4)
        valid = nn.functional.pad(valid, (1, 0), value=True)
        return self.nodes(m, ids), [(slice(None), geo, valid)]

    def forward(self, m, task, x):
        q, words, mask = task
        # Streaming batches restart their time index at zero on every call.
        start = x["events"][x["episode"], x["step"], 0].bool()
        merged = torch.zeros_like(q)
        for full in (True, False):
            rows = torch.where(start == full)[0]
            if not len(rows):
                continue
            if full:
                nodes, chunks = self.directory(
                    m, x["position"][rows], x["rotation"][rows]
                )
            else:
                nodes, chunks = self.neighborhood(m, x, rows)
            state, text, valid = q[rows], words[rows], mask[rows]
            for layer in self.rounds:
                state = layer(state, text, valid, nodes, chunks)
            merged = merged.index_copy(0, rows, state)
        z = self.norm(merged + self.fuse(merged))
        return z[:, None]


class SemanticGraph(nn.Module):
    """Encode a building independently of instructions or the agent's path."""

    def __init__(self, d, h, p):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(2 * d + 2), nn.Linear(2 * d + 2, h))
        self.edge = mlp(2 * h + 7, h, h + 1, p)
        self.graph = nn.LayerNorm(h)
        self.regions = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, h))
        self.pool = nn.Linear(h, h)
        self.room = mlp(2 * h, h, h, p)
        self.output = mlp(2 * h, h, d, p)
        self.topology = nn.Linear(h, d)
        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, m, language_adapter):
        # Map and instruction tokens start in the same frozen text feature space.
        words = language_adapter(m.descriptions.float())
        base = self.input(torch.cat([m.local, words, m.flags], -1))
        a, b = m.links
        edge = self.edge(torch.cat([base[a], base[b], m.link_features], -1)).float()
        gate = edge[:, -1:].sigmoid()
        message = edge[:, :-1] * gate
        # Contiguous incoming edges give reproducible sums on the GPU.
        aggregate = torch.segment_reduce(
            torch.cat([message, gate], -1), "sum", lengths=m.link_counts
        )
        pooled, norm = aggregate[:, :-1], aggregate[:, -1:]
        nodes = self.graph(base + pooled / norm.clamp_min(1))
        region = self.regions(torch.cat([m.local[m.regions], m.topology], -1))
        logits = (region @ self.pool(nodes).T).float() / math.sqrt(nodes.shape[1])
        # Empty rooms have no member evidence. Overlapping memberships are allowed.
        weight = logits.masked_fill(~m.members.T.bool(), -1e9).softmax(1) * m.members.T
        rooms = region + self.room(torch.cat([region, weight @ nodes], -1))
        feedback = m.members @ rooms / m.members.sum(1, keepdim=True).clamp_min(1)
        local = self.output(torch.cat([nodes, feedback], -1))
        return replace(
            m,
            local=m.local + self.scale * local,
            topology=m.topology + self.scale * self.topology(rooms),
        ), words
