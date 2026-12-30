"""Unpooled instance memories and shared sequence attention."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(din, d, out, drop=0.):
    return nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, out))


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2*d)
        self.out = nn.Linear(d, d)

    def forward(self, q, source, visible=None, *, projected=None):
        def split(z):
            return z.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = (self.kv(source) if projected is None else projected).chunk(2, -1)
        mask = None if visible is None else visible[:, None]
        result = F.scaled_dot_product_attention(split(self.query(q)), split(k), split(v), mask)
        return self.out(result.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attend = Attention(d, heads)
        self.drop = nn.Dropout(p)
        self.ff = nn.Sequential(nn.LayerNorm(d), mlp(d, 4*d, d, p))

    def forward(self, x, other=None, visible=None, *, projected=None):
        q = self.norm(x)
        x = x + self.drop(self.attend(q, q if other is None else other, visible, projected=projected))
        return x + self.drop(self.ff(x))


def relation_layout(m):
    """Immutable row layout shared by all views of the same scene."""
    a, b = m.links
    child, region = m.members.nonzero(as_tuple=True)
    room = m.regions[region]
    left, right = m.passages
    u = torch.cat((a, b, child, room, left))
    v = torch.cat((b, a, room, child, right))
    tail = torch.cat((torch.full_like(child, 4),
                      torch.full_like(room, 5), torch.full_like(left, 6)))
    order = v.argsort(stable=True)
    return u[order], v[order], tail, order, torch.bincount(v, minlength=len(m.xyz))


def relations(m, layout=None):
    # Direction, membership, approach and room-crossing links all use the
    # original instance index. They cannot add movement edges.
    u, v, tail, order, counts = relation_layout(m) if layout is None else layout
    obj = m.link_features[:, -1].long()
    kind = torch.cat((obj, obj+2, tail))
    delta = m.xyz[u] - m.xyz[v]
    ok = m.valid[u] & m.valid[v]
    delta = delta.masked_fill(~ok[:, None], 0)
    dist = delta.norm(dim=1, keepdim=True)
    rel = torch.cat((delta / (1+dist), dist.log1p(), ok[:, None].float()), 1)
    # The recorded directed edge features include the metric passage length.
    extra = m.link_features.new_zeros((len(u), m.link_features.size(1)))
    extra[:len(obj)] = m.link_features
    return u, v, kind[order], torch.cat((rel, extra[order]), 1), counts


class GraphLayer(nn.Module):
    """Local typed attention plus full self-attention over all instances."""
    def __init__(self, d, h, p):
        super().__init__()
        self.block = Block(d, h, p)
        self.qkv = nn.Linear(d, 3*d)
        self.heads = h
        self.merge = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, u, v, edge, counts):
        q, k, value = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).unbind(1)
        attr = edge.unflatten(1, (self.heads, -1))
        score = (q[v] * (k[u] + attr)).sum(2).float() / q.size(-1)**.5
        idx = v[:, None].expand_as(score)
        peaks = score.new_full((len(x), self.heads), -torch.inf)
        peaks.scatter_reduce_(0, idx, score.detach(), reduce="amax")
        w = (score - peaks[v]).exp()
        # relations() builds lengths by counting the same sorted destinations.
        # Their sum and non-negativity are guaranteed, no device readback needed.
        den = torch.segment_reduce(w, "sum", lengths=counts, unsafe=True)
        msg = (value[u]+attr).float() * (w / den[v].clamp_min(1e-12))[..., None]
        result = torch.segment_reduce(msg, "sum", lengths=counts, unsafe=True)
        return self.block((x + self.merge(result.flatten(1)))[None])[0]


class FlatGraph(nn.Module):
    def __init__(self, config):
        super().__init__()
        m = config["model"]
        d, h, p = m["hidden_dim"], m["attention_heads"], m["dropout"]
        self.text = nn.Sequential(nn.LayerNorm(m["text_dim"]), nn.Linear(m["text_dim"], d))
        self.kind = nn.Embedding(16, d)
        self.geometry = nn.Linear(6, d)
        self.edge_type = nn.Embedding(7, d)
        self.edge = mlp(12, d//2, d)
        self.layers = nn.ModuleList(GraphLayer(d, h, p) for _ in range(config["map_architecture"]["layers"]))
        self.norm = nn.LayerNorm(d)
        self._structure = {}
        self._layouts = {}

    @staticmethod
    def raw_structure(m, layout=None):
        offset = (m.xyz - m.xyz[m.rows].mean(0)).masked_fill(~m.valid[:, None], 0)
        geometry = torch.cat((offset / (1 + offset.norm(dim=1, keepdim=True)),
                              m.valid[:, None], m.flags), 1)
        return geometry, relations(m, layout)

    def layout(self, m):
        # A rotation changes xyz and link attributes, never the directed
        # adjacency or membership. Keep only raw indices, never graph activations.
        inputs = m.links, m.members, m.regions, m.passages
        versions = (len(m.xyz), *(x._version for x in inputs))
        prior = self._layouts.get(m.scene)
        if (prior is None or prior[1] != versions
                or any(old is not new for old, new in zip(prior[0], inputs, strict=True))):
            prior = self._layouts[m.scene] = inputs, versions, relation_layout(m)
        return prior[2]

    def structure(self, m):
        # Only immutable training inputs are shared. The learned graph features
        # and all dropout masks are recomputed after every optimizer step.
        if torch.is_inference_mode_enabled() or (not self.training and not torch.is_grad_enabled()):
            return self.raw_structure(m)
        inputs = (m.xyz, m.rows, m.valid, m.flags, m.links, m.link_features,
                  m.members, m.regions, m.passages)
        if any(t.requires_grad or t.is_inference() for t in inputs):
            return self.raw_structure(m)
        if not self.training:
            return self.raw_structure(m, self.layout(m))
        versions = tuple(t._version for t in inputs)
        entry = self._structure.get(m.scene)
        if entry is None or entry[0] is not m or entry[1] != versions:
            entry = self._structure[m.scene] = (m, versions, self.raw_structure(m, self.layout(m)))
        return entry[2]

    def forward(self, m):
        geometry, (u, v, types, features, counts) = self.structure(m)
        native = self.text(m.descriptions.float()) + self.kind(m.kind.long()) + self.geometry(geometry)
        edge = self.edge_type(types) + self.edge(features.float())
        x = native
        for layer in self.layers:
            x = layer(x, u, v, edge, counts)
        return native, self.norm(x)
