"""Three independent query updates over a shared, complete scene directory."""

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
    delta = (xyz[None] - position[:, None]) @ rotation
    delta = delta.float() * valid[None, :, None]
    dist = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        [
            delta / (1 + dist),
            torch.log1p(dist),
            torch.exp(-dist),
            valid[None, :, None].expand(len(position), -1, -1),
        ],
        -1,
    ), dist[..., 0]


class MapAdapters(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.adapters = nn.ModuleDict(
            {
                name: nn.Sequential(nn.LayerNorm(d), mlp(d, d, d, p))
                for name in ("local", "content", "topology")
            }
        )

    def forward(self, memory):
        # Do not persist outputs of trainable adapters in the frozen scene cache.
        values = {}
        for name, module in self.adapters.items():
            x = getattr(memory, name)
            values[name] = x + module(x)
        return replace(memory, **values)


class LocalRead(nn.Module):
    """Eight heads for each of the near, task and passage queries.

    Only the query-to-chunk scores are materialized. All chunks contribute to
    the same softmax. An empty stream contributes exactly zero.
    """

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.width = d // heads
        self.norm = nn.LayerNorm(d)
        self.node_norm = nn.LayerNorm(d)
        self.keys = nn.Linear(d, d)
        self.values = nn.Linear(d, d)
        self.spatial = mlp(6, 32, 16, 0.0)
        self.questions = nn.Linear(d, 3 * (d + heads * 16))
        self.mix = nn.Linear(d + heads * 16, d)
        self.gate = nn.Linear(d, 3)

    def forward(self, q, nodes, chunks, membership, alpha):
        b, h, w = len(q), self.heads, self.width
        normalized = self.norm(q)
        query = self.questions(normalized).view(b, 3, h, w + 16).transpose(1, 2)
        maximum = q.new_full((b, h, 3, 1), -torch.inf, dtype=torch.float32)
        denom = torch.zeros_like(maximum)
        moment = maximum.new_zeros(b, h, 3, w + 16)
        for sl, geo, keep in chunks:
            node = self.node_norm(nodes[sl])
            keys = self.keys(node).view(-1, h, w)
            values = self.values(node).view(-1, h, w)
            spatial = self.spatial(geo)
            raw = torch.einsum("bhqd,nhd->bhqn", query[..., :w], keys)
            raw = raw + torch.einsum("bhqd,bnd->bhqn", query[..., w:], spatial)
            weights = alpha @ membership[sl].T
            bias = torch.log(weights.float() + 0.01)
            score = (
                raw.float() / math.sqrt(w + 16)
                + torch.stack([torch.zeros_like(bias), bias, bias], 1)[:, None]
            )
            score = score.masked_fill(~keep[:, None], -torch.inf)
            peak = torch.maximum(maximum, score.amax(-1, keepdim=True)).detach()
            origin = peak.masked_fill(peak.isneginf(), 0.0)
            rescale = (maximum - origin).exp()
            weights = (score - origin).exp()
            with torch.autocast(q.device.type, enabled=False):
                update = torch.cat(
                    [
                        torch.einsum("bhqn,nhd->bhqd", weights, values.float()),
                        torch.einsum("bhqn,bnd->bhqd", weights, spatial.float()),
                    ],
                    -1,
                )
            moment = moment * rescale + update
            denom = denom * rescale + weights.sum(-1, keepdim=True)
            maximum = peak
        streams = (moment / denom.clamp_min(1)).transpose(1, 2).flatten(2)
        channels = self.mix(streams).masked_fill(~denom.any(1), 0)
        return (channels * self.gate(normalized).sigmoid()[..., None]).sum(1)


class Interaction(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, h, p = m["hidden_dim"], m["attention_heads"], m["dropout"]
        self.lang_norm = nn.LayerNorm(d)
        self.language = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.region_norm = nn.LayerNorm(d)
        self.region = nn.MultiheadAttention(d, h, batch_first=True)
        self.local = LocalRead(d, h)
        self.ffn = nn.Sequential(nn.LayerNorm(d), mlp(d, m["ffn_dim"], d, p))
        self.dropout = nn.Dropout(p)

    def forward(self, q, words, mask, rooms, nodes, chunks, membership):
        language, _ = self.language(
            self.lang_norm(q)[:, None],
            words,
            words,
            key_padding_mask=~mask,
            need_weights=False,
        )
        q = q + self.dropout(language[:, 0])
        if rooms.size(1):
            context, weights = self.region(self.region_norm(q)[:, None], rooms, rooms)
            q = q + self.dropout(context[:, 0])
            # Collapse C/T attention only after reading both typed records.
            alpha = weights[:, 0].float().view(len(q), 2, -1).sum(1)
        else:
            alpha = q.new_zeros(len(q), 0)
        q = q + self.dropout(self.local(q, nodes, chunks, membership, alpha))
        return q + self.dropout(self.ffn(q)), alpha


class Reader(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, p = m["hidden_dim"], m["dropout"]
        self.chunk = m["chunk"]
        self.near = m["near_m"]
        self.pose = mlp(9, 128, d, p)
        self.language = Language(m)
        self.query = mlp(3 * d, d, d, p)
        self.room_types = nn.Embedding(2, d)
        self.room_geometry = mlp(6 + 4 + 2, 128, d, p)
        self.room_norm = nn.LayerNorm(d)
        self.kind_embedding = nn.Embedding(len(KINDS), d)
        self.approach = nn.Linear(1, d, bias=False)
        self.rounds = nn.ModuleList(
            Interaction(m) for _ in range(m["interaction_rounds"])
        )
        self.fuse = mlp(d, m["output_ffn_dim"], d, p)
        self.norm = nn.LayerNorm(d)

    def ask(self, h, rotation, words, mask, episode):
        pose = self.pose(rotation.flatten(1))
        sequence, summary = self.language(words, mask)
        query = self.query(torch.cat([summary[episode], h, pose], -1))
        return query, sequence[episode], mask[episode]

    def forward(self, m, task, position, rotation, current, visits):
        q, words, mask = task
        r = m.regions
        geo, _ = relative(m.xyz[r], position, rotation, m.valid[r])
        dynamic = self.room_geometry(
            torch.cat(
                [
                    geo,
                    m.flags.expand(len(q), -1, -1),
                    current[..., None],
                    visits.log1p()[..., None],
                ],
                -1,
            )
        )
        typed = torch.stack([m.content, m.topology]) + self.room_types.weight[:, None]
        rooms = self.room_norm(typed[None] + dynamic[:, None]).flatten(1, 2)
        nodes = (
            m.local
            + self.kind_embedding(m.kind)
            + self.approach(m.approach[:, None].float())
        )

        chunks = []
        for start in range(0, len(nodes), self.chunk):
            sl = slice(start, start + self.chunk)
            geo, dist = relative(m.xyz[sl], position, rotation, m.valid[sl])
            nearby = (current.float() @ m.membership[sl].T > 0) | (
                (dist <= self.near) & m.valid[sl]
            )
            local = (m.kind[sl] != KINDS.index("region")).expand(len(q), -1)
            keep = torch.stack(
                [nearby & local, local, m.passage[sl].expand(len(q), -1)], 1
            )
            chunks.append((sl, geo, keep))

        for layer in self.rounds:
            q, alpha = layer(q, words, mask, rooms, nodes, chunks, m.membership)
        z = self.norm(q + self.fuse(q))
        return z[:, None], dict(region_weights=alpha, read_nodes=len(nodes))
