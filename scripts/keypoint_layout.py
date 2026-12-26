"""Immutable graph indexing for repeated Nav2 reads during navigation training.

The encoder checkpoint is loaded from the pinned static-map implementation.
Keep its parameter names, operation order, dropout, and reduction algorithms.
Only cache results determined by the input graph, never model activations.
"""
import torch

from cognitive_vln.static_map.data import KINDS
from cognitive_vln.static_map.directory import memberships
from cognitive_vln.static_map.map_index import DIRECT
from cognitive_vln.static_map.memory import IndexedMapMemory
from cognitive_vln.static_map.passage import connectivity, walks
from cognitive_vln.static_map.spatial import write_positions
from cognitive_vln.static_map.views import check


class SceneLayout:
    @torch.no_grad()
    def __init__(self, view, index, steps):
        self.view, self.index = view, index
        routes = check(view, index)
        self.rooms = routes.region_rows
        self.local = routes.local_message_index
        self.edges = view.edge_index[:, self.local]

        def remap(rows, edges):
            col = torch.full_like(view.kind, -1)
            col[rows] = torch.arange(len(rows), device=rows.device)
            return col[edges]

        self.anchors = view.decision_flags.any(1).nonzero().flatten()
        self.anchor_edges = remap(self.anchors, view.decision_edges)
        self.portals = (view.kind == KINDS.index("portal")).nonzero().flatten()
        high = torch.cat([self.rooms, self.portals])
        self.high = routes.topology_message_index
        self.high_edges = remap(high, view.edge_index[:, self.high])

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
            state = layer(state, self.anchor_edges, features)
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
            x = block(x, self.high_edges, attr[self.high])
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
        h = model.local_encoder(h0, self.edges, local_attr)
        h = self.decisions(model.decision_encoder, h)
        evidence, semantic, spatial = model.inventory(v, index, h)
        c, valid = self.content(model.region_content_encoder, h, h0[self.rooms])
        c = c + evidence
        t = self.topology(model, c, h, attr)
        u = model.region_to_local(h, c, t, index)
        local = model.local_output(model.local_refine(u, self.edges, local_attr)).float()
        context = model.content_output(c).float()
        with torch.autocast(c.device.type, enabled=False):
            base = model.content_mix(.45 * context) + 3 * semantic
            c = write_positions(base, model.content_mix, *spatial, model.ridge)
        return IndexedMapMemory(local.index_copy(0, self.rooms, c), c,
                                model.topology_output(t).float(), self.rooms, valid)
