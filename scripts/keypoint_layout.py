"""Immutable graph indexing for repeated Nav2 reads during navigation training.

The encoder checkpoint is loaded from the pinned static-map implementation.
Reuse its parameters, edge order, dropout and message normalization.
Only cache results determined by the input graph, never model activations.
"""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from cognitive_vln.static_map.data import KINDS
from cognitive_vln.static_map.directory import memberships
from cognitive_vln.static_map.map_index import DIRECT
from cognitive_vln.static_map.memory import IndexedMapMemory
from cognitive_vln.static_map.passage import connectivity, walks
from cognitive_vln.static_map.spatial import write_positions
from cognitive_vln.static_map.views import check


class GraphMessages:
    """Row reductions for the static map's edge-aware TransformerConv blocks.

    Only the reduction indices are shared across channel dimensions. The
    projections, attention and messages are recomputed with live parameters.
    """

    def __init__(self, edge):
        self.edge = edge
        self.source, self.target = edge
        # The deterministic CUDA scatter kernel uses a different reduction
        # order for destinations with a whole warp or more of incident edges.
        self.rowwise = edge.is_cuda and self.short_rows(self.target)

    @staticmethod
    def short_rows(target):
        # This is checked once per immutable relation graph, outside the step.
        return bool(target.numel()) and int(target.cpu().bincount().max()) < 32

    def sum(self, values, n):
        # Keep FP32 accumulation even when the message features are BF16.
        out = values.new_zeros((n, *values.shape[1:]), dtype=torch.float32)
        return out.index_add_(0, self.target, values.float()).to(values.dtype)

    def block(self, layer, h, features):
        if not self.rowwise:
            return layer(h, self.edge, features)
        attn = layer.attention
        if not attn.concat or attn.root_weight or attn.lin_edge is None or attn.aggr != "add":
            raise ValueError("Unexpected static map attention configuration")
        n, heads, width = len(h), attn.heads, attn.out_channels
        x = layer.norm(h)
        dst, src = self.target, self.source
        query = attn.lin_query(x).view(n, heads, width).index_select(0, dst)
        key = attn.lin_key(x).view(n, heads, width).index_select(0, src)
        value = attn.lin_value(x).view(n, heads, width).index_select(0, src)
        edge = attn.lin_edge(features).view(-1, heads, width)
        score = (query * (key + edge)).sum(-1) / math.sqrt(width)
        peak = score.new_zeros(n, heads).scatter_reduce_(
            0, dst[:, None].expand_as(score), score.detach(), reduce="amax", include_self=False
        )
        weights = (score - peak.index_select(0, dst)).exp()
        denom = self.sum(weights, n) + 1e-16
        weights = F.dropout(weights / denom.index_select(0, dst), attn.dropout, attn.training)
        messages = self.sum((value + edge) * weights[..., None], n)
        h = h + layer.project(messages.flatten(1))
        return h + layer.ffn(h)

    def local(self, encoder, h, attr):
        if not self.rowwise:
            return encoder(h, self.edge, attr)
        # Match the pinned encoder's checkpoint boundaries. Changing them
        # changes cuDNN GRU dropout in subsequent chunks of the same update.
        for block in encoder.blocks:
            if encoder.training and self.edge.size(1) > 24000:
                h = checkpoint(self.block, block, h, attr, use_reentrant=False)
            else:
                h = self.block(block, h, attr)
        return h


class SceneLayout:
    @torch.no_grad()
    def __init__(self, view, index, steps):
        self.view, self.index = view, index
        routes = check(view, index)
        self.rooms = routes.region_rows
        self.local = routes.local_message_index
        self.edges = GraphMessages(view.edge_index[:, self.local])

        def remap(rows, edges):
            col = torch.full_like(view.kind, -1)
            col[rows] = torch.arange(len(rows), device=rows.device)
            return col[edges]

        self.anchors = view.decision_flags.any(1).nonzero().flatten()
        self.anchor_edges = GraphMessages(remap(self.anchors, view.decision_edges))
        self.portals = (view.kind == KINDS.index("portal")).nonzero().flatten()
        high = torch.cat([self.rooms, self.portals])
        self.high = routes.topology_message_index
        self.high_edges = GraphMessages(remap(high, view.edge_index[:, self.high]))

        nodes, owners = memberships(index)
        kind = view.kind[nodes]
        direct = (index["region_member_source"] & DIRECT) != 0
        masks = (
            (kind == KINDS.index("object")) & direct,
            (kind == KINDS.index("geometry")) | (kind == KINDS.index("approach")),
            kind == KINDS.index("portal"),
            view.decision_flags[nodes].any(1) & direct,
        )
        self.groups = tuple((nodes[m], owners[m]) for m in masks)
        if len(self.rooms):
            with torch.autocast(view.kind.device.type, enabled=False):
                prob, degree = walks(connectivity(index), steps)
                self.visible = (prob.sum(-1) > 0).fill_diagonal_(True)
                enc = (prob * 100).log1p()
                self.walk = torch.cat([enc.diagonal(dim1=0, dim2=1).T, degree.log1p()], -1)
                self.pairs = torch.cat([enc, enc.transpose(0, 1)], -1)
                self.connected = degree > 0

    def decisions(self, model, h):
        rows = self.anchors
        if not len(rows):
            return h
        features = model.edge(self.view.decision_features)
        state = h[rows] + model.role(self.view.decision_flags[rows].float())
        for layer in model.layers:
            state = self.anchor_edges.block(layer, state, features)
        updated = h[rows] + model.gate(h[rows]) * (state - h[rows])
        return h.index_copy(0, rows, updated.to(h.dtype))

    def content(self, model, h, own):
        n = len(self.rooms)
        groups, flags = zip(*(pool(h[rows], owner, n)
                              for pool, (rows, owner) in zip(model.groups, self.groups[:3], strict=True)))
        valid = torch.stack(flags, 1)
        rows, owner = self.groups[3]
        anchors, _ = model.anchors(h[rows], owner, n)
        rows, owner = self.groups[0]
        counts = model.count(h[rows], owner, n)
        return model.fuse(torch.cat([own, *groups, counts, anchors, valid.float()], 1)), valid

    def topology(self, model, c, h, attr):
        if not len(self.rooms):
            return c.clone()
        x = torch.cat([c, h[self.portals]])
        for block in model.region_topology_encoder.blocks:
            x = self.high_edges.block(block, x, attr[self.high])
        state = x[:len(self.rooms)]
        passage = model.passage
        nodes = passage.state(state) + passage.structure(self.walk)
        edge = passage.pair(self.pairs)
        for layer in passage.layers:
            nodes, edge = layer(nodes, edge, self.visible)
        aggregate = (edge * self.visible[..., None]).sum(1) / self.visible.sum(1, keepdim=True)
        residual = passage.output(nodes + .2 * aggregate)
        rms = state.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()
        return state + passage.scale * rms * residual * self.connected

    def encode(self, model):
        v, index = self.view, self.index
        h0 = model.node_features(v)
        attr = model.relation(v.edge_relation) + model.edge(v.edge_features)
        local_attr = attr[self.local]
        h = self.edges.local(model.local_encoder, h0, local_attr)
        h = self.decisions(model.decision_encoder, h)
        evidence, semantic, spatial = model.inventory(v, index, h)
        c, valid = self.content(model.region_content_encoder, h, h0[self.rooms])
        c = c + evidence
        t = self.topology(model, c, h, attr)
        u = model.region_to_local(h, c, t, index)
        local = model.local_output(self.edges.local(model.local_refine, u, local_attr)).float()
        context = model.content_output(c).float()
        with torch.autocast(c.device.type, enabled=False):
            base = model.content_mix(.45 * context) + 3 * semantic
            c = write_positions(base, model.content_mix, *spatial, model.ridge)
        return IndexedMapMemory(local.index_copy(0, self.rooms, c), c,
                                model.topology_output(t).float(), self.rooms, valid)
