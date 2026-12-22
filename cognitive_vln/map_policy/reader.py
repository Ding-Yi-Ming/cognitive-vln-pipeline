"""Hierarchical attention over V3 regions and their indexed members."""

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
        self.adapter = nn.Sequential(nn.LayerNorm(d), mlp(d, d, d, p))

    def forward(self, memory):
        return replace(
            memory,
            local=memory.local + self.adapter(memory.local),
            topology=memory.topology + self.adapter(memory.topology),
        )


def hierarchical_weights(scores, regions, members, gates):
    """Allocate mass to regions, then normalize within each region across chunks.

    Scores are ordered as the original graph followed by its topology rows.
    The gates mix content with topology and region summaries with their members.
    """
    n = scores.size(-1) - len(regions)
    if not len(regions):
        return scores.softmax(-1)
    content, topology = scores[..., regions], scores[..., n:]
    semantic, summary = gates.split(1, dim=-1)
    # Keep all regions readable, including parents with no direct local rows.
    c = semantic * content.softmax(-1)
    t = (1 - semantic) * topology.softmax(-1)
    room = torch.zeros_like(scores[..., :n]).index_copy(-1, regions, c)
    room = torch.cat([room, t], dim=-1)
    if not members.size(1):
        return room

    # One edge per association, including shared boundaries. No dense R x N mask.
    rows, owner = members
    logits = scores[..., rows]
    index = owner.expand_as(logits)
    # The last group is only active for nodes without a V3 association.
    maxima = scores.new_full((*scores.shape[:-1], len(regions) + 1), -torch.inf)
    maxima.scatter_reduce_(-1, index, logits.detach(), reduce="amax")
    weights = (logits - maxima.gather(-1, index)).exp()
    denom = torch.zeros_like(maxima).scatter_add_(-1, index, weights)
    conditional = weights / denom.gather(-1, index)
    # Renormalize only the local branch over groups with at least one member.
    empty = maxima.isneginf()

    def prior(values):
        return (
            torch.nn.functional.pad(values, (0, 1))
            .masked_fill(empty, -torch.inf)
            .softmax(-1)
        )

    mixture = semantic * prior(content) + (1 - semantic) * prior(topology)
    mass = conditional * mixture.gather(-1, index)
    local = torch.zeros_like(scores).scatter_add_(-1, rows.expand_as(mass), mass)
    return summary * room + (1 - summary) * local


class HierarchicalRead(nn.Module):
    """Each head uses one query for the three levels of the map read."""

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

        # Equal initial branch weights preserve the baseline projection initialization.
        self.gates = nn.Parameter(torch.zeros(heads, 2, self.width + 16))

    def forward(self, q, nodes, chunks, regions, members):
        b, h, w = len(q), self.heads, self.width
        query = self.questions(self.norm(q)).view(b, h, w + 16)
        gates = torch.einsum("bhd,hkd->bhk", query, self.gates).float().sigmoid()
        scores, values = [], []
        for sl, geo in chunks:
            node = self.node_norm(nodes[sl])
            keys = self.keys(node).view(-1, h, w)
            spatial = self.spatial(geo)
            raw = torch.einsum("bhd,nhd->bhn", query[..., :w], keys)
            raw = raw + torch.einsum("bhd,bnd->bhn", query[..., w:], spatial)
            scores.append(raw.float() / math.sqrt(w + 16))
            values.append((sl, self.values(node).view(-1, h, w), spatial))

        # Only linear-size logits cross chunk boundaries. A region may span chunks.
        with torch.autocast(q.device.type, enabled=False):
            weights = hierarchical_weights(
                torch.cat(scores, -1), regions, members, gates
            )
            moment = weights.new_zeros(b, h, w + 16)
            for sl, node_values, spatial in values:
                part = weights[..., sl]
                moment = moment + torch.cat(
                    [
                        torch.einsum("bhn,nhd->bhd", part, node_values.float()),
                        torch.einsum("bhn,bnd->bhd", part, spatial.float()),
                    ],
                    -1,
                )
        return self.mix(moment.flatten(1))


class Interaction(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, h, p = m["hidden_dim"], m["attention_heads"], m["dropout"]
        self.lang_norm = nn.LayerNorm(d)
        self.language = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.map_read = HierarchicalRead(d, h)
        self.ffn = nn.Sequential(nn.LayerNorm(d), mlp(d, m["ffn_dim"], d, p))
        self.dropout = nn.Dropout(p)

    def forward(self, q, words, mask, nodes, chunks, regions, members):
        language, _ = self.language(
            self.lang_norm(q)[:, None],
            words,
            words,
            key_padding_mask=~mask,
            need_weights=False,
        )
        q = q + self.dropout(language[:, 0])
        q = q + self.dropout(self.map_read(q, nodes, chunks, regions, members))
        return q + self.dropout(self.ffn(q))


class Reader(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, p = m["hidden_dim"], m["dropout"]
        self.chunk = m["chunk"]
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

    def ask(self, h, rotation, words, mask, episode):
        pose = self.pose(rotation.flatten(1))
        sequence, summary = self.language(words, mask)
        query = self.query(torch.cat([summary[episode], h, pose], -1))
        return query, sequence[episode], mask[episode]

    def forward(self, m, task, position, rotation):
        q, words, mask = task
        nodes = (
            m.local
            + self.kind_embedding(m.kind)
            + self.approach(m.approach[:, None].float())
        )

        # Append topology only for attention. Actions and graph distances always
        # use the original node indices, even when a scene has no region records.
        nodes = torch.cat([nodes, m.topology + self.kind_embedding.weight[-1]])
        xyz = torch.cat([m.xyz, m.xyz[m.regions]])
        valid = torch.cat([m.valid, m.valid[m.regions]])
        chunks = []
        for start in range(0, len(nodes), self.chunk):
            sl = slice(start, start + self.chunk)
            geo, _ = relative(xyz[sl], position, rotation, valid[sl])
            chunks.append((sl, geo))

        for layer in self.rounds:
            q = layer(q, words, mask, nodes, chunks, m.regions, m.members)
        z = self.norm(q + self.fuse(q))
        return z[:, None], dict(read_nodes=len(m.ids), read_topology=len(m.topology))
