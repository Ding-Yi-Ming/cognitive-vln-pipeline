"""Instruction-conditioned refinement of the existing V3 routing map.

Adapted from ETP-R1's symmetric graph/language fusion and text-guided
readout. Our map is available before the first action. Operate on the
existing route centers and their rooms once per prefix, never on future
states. Directed travel and shared regions replace viewpoint adjacency.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .reader import mlp


class MapRefinement(nn.Module):
    def __init__(self, map_dim, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.members = nn.Sequential(
            nn.LayerNorm(map_dim), nn.Linear(map_dim, 2 * width)
        )
        self.room = nn.Sequential(
            nn.LayerNorm(2 * map_dim), nn.Linear(2 * map_dim, width)
        )
        self.room_text = nn.MultiheadAttention(width, heads, batch_first=True)
        self.room_query = nn.Linear(width, width)
        self.text_norm = nn.LayerNorm(width)
        self.map_norm = nn.LayerNorm(width)
        self.read_instruction = nn.MultiheadAttention(width, heads, batch_first=True)
        self.read_map = nn.MultiheadAttention(width, heads, batch_first=True)
        self.text_context = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.edges = mlp(4, 32, heads, 0.0)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.message = nn.Linear(width, width)
        self.update = nn.Sequential(
            nn.LayerNorm(width), mlp(width, 4 * width, width, dropout)
        )
        self.read_again = nn.MultiheadAttention(width, heads, batch_first=True)
        self.text_update = nn.Sequential(
            nn.LayerNorm(width), mlp(width, 2 * width, width, dropout)
        )
        self.output = nn.Sequential(
            nn.LayerNorm(2 * width), mlp(2 * width, 2 * width, width, dropout)
        )
        self.dropout = nn.Dropout(dropout)
        # The initial policy reproduces the parent policy before the first update.
        self.residual = nn.Parameter(torch.zeros(2))

    def relations(self, memory):
        cost = memory.travel[memory.centers].float()
        reachable = cost.isfinite()
        d = cost.masked_fill(~reachable, 0)
        regions = memory.center_regions
        shared = regions @ regions.T
        features = torch.stack(
            (d.log1p(), (-cost).exp(), shared, reachable.float()), -1
        )
        bias = self.edges(features).permute(2, 0, 1).contiguous()
        # Never manufacture connectivity. Each center reaches itself.
        return bias.masked_fill(~reachable[None], -torch.inf)

    def room_evidence(self, memory, words, padding):
        # Regions select their own relevant members for each instruction.
        # No assignment of feature channels to particular landmark classes.
        room = self.room(torch.cat([memory.local[memory.regions], memory.topology], -1))
        room = room.unsqueeze(0).expand(len(words), -1, -1)
        context = self.room_text(
            room, words, words, key_padding_mask=padding, need_weights=False
        )[0]
        keys, values = self.members(memory.local).chunk(2, -1)
        scores = self.room_query(room + context) @ keys.T / keys.size(-1) ** 0.5
        members = memory.members.T
        weight = scores.float().masked_fill(~members.bool(), -1e9).softmax(-1) * members
        return memory.center_regions @ (weight @ values)

    def forward(self, memory, cells, text, padding, reachable):
        nodes = self.map_norm(cells)
        words = self.text_norm(text)
        if len(memory.regions):
            nodes = nodes + self.room_evidence(memory, words, padding)
        v = self.read_instruction(
            nodes, words, words, key_padding_mask=padding, need_weights=False
        )[0]
        # A batch may contain starts on opposite sides of a disconnected map.
        t = self.read_map(
            words, nodes, nodes, key_padding_mask=~reachable, need_weights=False
        )[0]
        text_state = self.text_context(
            words + self.dropout(t), src_key_padding_mask=padding
        )
        nodes = nodes + self.dropout(v)
        n, k, h = nodes.shape
        qkv = self.project(nodes).view(n, k, 3, self.heads, h // self.heads)
        q, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relations(memory).to(q.dtype)
        att = F.scaled_dot_product_attention(q, key, value, attn_mask=bias[None])
        nodes = nodes + self.dropout(self.message(att.transpose(1, 2).reshape(n, k, h)))
        nodes = nodes + self.dropout(self.update(nodes))
        matched = self.read_again(
            nodes, text_state, text_state, key_padding_mask=padding, need_weights=False
        )[0]
        matched = matched + self.text_update(matched)
        update = self.output(torch.cat([nodes, matched], -1))
        # Learn the gain independently for the map cells and the route queries.
        return cells + self.residual[0] * update, text + self.residual[1] * text_state
