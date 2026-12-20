"""Local message passing, region queries and sparse topological exchange."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import TransformerConv

from .config import validate_architecture
from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS
from .global_blocks import CountContext, GlobalPool, GlobalToRegion
from .memory import EncoderMemory, means
from .views import VisibleView, hierarchy


class Block(nn.Module):
    def __init__(self, D, HEADS, EDGE_DIM, DROPOUT, multiplier):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.attention = TransformerConv(
            D, D // HEADS, heads=HEADS, edge_dim=EDGE_DIM, dropout=DROPOUT, root_weight=False
        )
        self.project = nn.Sequential(nn.Linear(D, D, bias=False), nn.Dropout(DROPOUT))
        self.ffn = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, multiplier * D),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(multiplier * D, D),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x, edge, attr):
        if edge is not None:
            x = x + self.project(self.attention(self.norm(x), edge, attr))
        return x + self.ffn(x)


class RegionPool(nn.Module):
    """Ragged learned queries. A sparse edge list implements the attention mask."""

    def __init__(self, D, HEADS, EDGE_DIM, DROPOUT, cfg):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(cfg["max_tokens"], D) * D**-0.5)
        self.read = TransformerConv(
            (D, D), D // HEADS, heads=HEADS, edge_dim=EDGE_DIM, dropout=DROPOUT, root_weight=False
        )
        self.norm = nn.LayerNorm(D)
        self.summary = nn.Linear(D, D, bias=False)

        self.step = cfg['references_per_token']
        self.count = CountContext(D) if cfg['object_sum_branch'] else None

    def forward(self, x, routes, edge, attr):
        rooms = routes.region_rows
        src, dst = edge
        ids = torch.zeros(len(x), dtype=torch.long, device=x.device)
        ids[rooms] = torch.arange(len(rooms), device=x.device)
        group = ids[dst]
        counts = torch.zeros_like(rooms).scatter_add_(0, group, torch.ones_like(group))

        sizes = ((counts + self.step - 1) // self.step).clamp(1, len(self.queries))
        valid = torch.arange(len(self.queries), device=x.device)[None] < sizes[:, None]
        owner, slot = valid.nonzero(as_tuple=True)
        query = self.queries[slot] + x[rooms[owner]]
        ref, k = valid[group].nonzero(as_tuple=True)
        dest = (sizes.cumsum(0) - sizes)[group[ref]] + k
        links = torch.stack((src[ref], dest))
        update = self.read((x, query), links, attr[ref])
        slots = self.norm(query + update)
        if self.count is not None:
            delta = self.count(x[routes.member_node_rows], routes.member_region_index, len(rooms))
            slots = slots + delta[owner]
        pooled = torch.zeros_like(x[rooms]).index_add(0, owner, slots.to(x.dtype))
        context = self.summary(pooled / sizes[:, None]).to(x.dtype)
        return x.index_add(0, rooms, context), slots, owner


class Encoder(nn.Module):
    def __init__(self, schema, dim, cfg):
        super().__init__()
        validate_architecture(cfg)
        D, HEADS, EDGE_DIM, DROPOUT = (cfg[k] for k in ('hidden_dim', 'heads', 'edge_dim', 'dropout'))

        def block():
            return Block(D, HEADS, EDGE_DIM, DROPOUT, cfg['ffn_multiplier'])

        out = cfg['memory_dim']
        self.kind = nn.Embedding(len(KINDS) + 1, D)
        self.properties = nn.Embedding(len(schema["attrs"]) + 3, 32)
        self.attribute = nn.Linear(32 * len(DISCRETE), D)
        self.numeric = nn.Sequential(nn.Linear(3 * len(FIELDS), D), nn.GELU(), nn.Linear(D, D))
        self.mask = nn.Parameter(torch.zeros(D))
        self.fuse = nn.Sequential(nn.LayerNorm(4 * D), nn.Linear(4 * D, D), nn.LayerNorm(D))
        self.relation = nn.Embedding(2 * len(RELATIONS), EDGE_DIM)
        self.edge = nn.Linear(2 * len(EDGE_FIELDS), EDGE_DIM)
        self.blocks = nn.ModuleList(block() for _ in range(cfg['local_layers']))
        self.pool = RegionPool(D, HEADS, EDGE_DIM, DROPOUT, cfg['region'])
        self.topology = nn.ModuleList(block() for _ in range(cfg['region_layers']))
        self.feedback = TransformerConv(
            D, D // HEADS, heads=HEADS, edge_dim=EDGE_DIM, root_weight=False, dropout=DROPOUT
        )
        self.output = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, out), nn.LayerNorm(out))
        # Keep all common parameter initializations independent of input width.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Sequential(nn.Linear(dim, D), nn.LayerNorm(D))

        g = cfg['global']
        with torch.random.fork_rng(devices=[]):
            self.refine = nn.ModuleList(block() for _ in range(cfg['local_refine_layers']))
        self.global_pool = self.broadcast = None
        if g['enabled']:
            self.global_pool = GlobalPool(D, HEADS, DROPOUT, g)
            self.global_output = nn.Linear(D, out)
            if g['feedback'] == 'gated':
                self.broadcast = GlobalToRegion(D, out, DROPOUT, g)

    def batch(self, views):
        return [self(v) for v in views]

    def forward(self, v: VisibleView):
        if not isinstance(v, VisibleView):
            raise TypeError('Encoder accepts a sanitized VisibleView only')
        routes = hierarchy(v)
        rooms = routes.region_rows
        numeric = torch.cat((v.numeric, v.numeric_valid.float(), v.numeric_hidden.float()), 1)
        kind = self.kind(v.kind.masked_fill(v.kind_hidden, len(KINDS)))
        attr = self.properties(
            v.categorical.masked_fill(v.categorical < 0, self.properties.num_embeddings - 1)
        )
        sem = torch.where(v.text_hidden[:, None], self.mask, self.projection(v.text))
        x = self.fuse(torch.cat((kind, self.numeric(numeric), self.attribute(attr.flatten(1)), sem), 1))
        edge = v.edge_index
        attr = self.relation(v.edge_relation) + self.edge(v.edge_features)
        local = routes.local_message_index
        le, la = (None, None) if v.no_gnn else (edge[:, local], attr[local])

        def propagate(block, x):
            if self.training and le is not None and le.size(1) > 24000:
                return checkpoint(block, x, le, la, use_reentrant=False)
            return block(x, le, la)

        for block in self.blocks:
            x = propagate(block, x)
        owner = torch.arange(len(rooms), device=x.device)
        slots = x[rooms]
        if len(rooms) and not v.no_gnn:
            up = routes.up_message_index
            x, slots, owner = self.pool(x, routes, edge[:, up], attr[up])
            high = (
                ((v.kind == KINDS.index('region')) | (v.kind == KINDS.index('portal')))
                .nonzero()
                .flatten()
            )
            topo = routes.topology_message_index
            he = torch.searchsorted(high, edge[:, topo].contiguous())
            h = x[high]
            for block in self.topology:
                h = block(h, he, attr[topo])
            x = x.index_copy(0, high, h.to(x.dtype))
            slots = slots + x[rooms[owner]]
        context = means(slots, owner, len(rooms))
        debug = {}
        enabled = self.global_pool is not None and not v.no_gnn
        if enabled:
            hidden, norm, count = self.global_pool(
                context[routes.base_region_mask], x[routes.unassigned_rows]
            )
            glob = self.global_output(hidden).float()
            debug.update(sum_norm=norm, input_count=count, global_norm=glob.detach().norm())
            if self.broadcast is not None and len(rooms):
                delta, gate = self.broadcast(context, glob)
                debug['gate'] = gate
                context = context + delta
                slots = slots + delta[owner]
        else:
            glob = x.new_empty((0, self.output[1].out_features))
        if len(rooms) and not v.no_gnn:
            x = x.index_copy(0, rooms, context.to(x.dtype))
            down = routes.down_message_index
            x = x + self.feedback(x, edge[:, down], attr[down]).to(x.dtype)
        for block in self.refine:
            local_rows = routes.local_rows
            x = x.index_copy(0, local_rows, propagate(block, x)[local_rows].to(x.dtype))
        z, r = self.output(x).float(), self.output(slots).float()
        z = z.index_copy(0, rooms, means(r, owner, len(rooms)))
        return EncoderMemory(z, r, owner, rooms, glob, enabled, debug)


class Contents(nn.Module):
    def __init__(self, d, classes):
        super().__init__()
        self.presence = nn.Linear(d, classes)
        self.count = nn.Linear(d, classes)

    def forward(self, x):
        return self.presence(x).float(), F.softplus(self.count(x).float())


def region_features(regions, pairs, global_tokens=None):
    a, b = regions[pairs[0]], regions[pairs[1]]
    # Symmetric features for verified, undirected MP3D crossings.
    parts = [a + b, (a - b).abs(), a * b]
    if global_tokens is not None:
        summary = global_tokens.mean(0) if len(global_tokens) else a.new_zeros(a.size(1))
        parts.append(summary.expand_as(a))
    return torch.cat(parts, 1)


def pair_head(d, fused=False):
    return nn.Sequential(nn.Linear((4 if fused else 3) * d, d), nn.GELU(), nn.Linear(d, 5))


class Tasks(nn.Module):
    """Decoders see only final memory and requested pair indices / relation queries.

    A query relation in link_score asks 'does this relation exist?'; it is not
    evidence of its existence. The rel-classification head gets no relation ID.
    """

    def __init__(self, schema, dim, cfg):
        super().__init__()
        D = cfg['memory_dim']
        with torch.random.fork_rng(devices=[]):
            self.encoder = Encoder(schema, dim, cfg)
        self.numeric = nn.Linear(D, len(FIELDS) * 2)
        self.contents = Contents(D, len(schema["object_labels"]))
        self.category = nn.Linear(D, len(schema["labels"]))
        self.node_type = nn.Linear(D, len(KINDS))
        self.attribute_decoder = nn.ModuleList(nn.Linear(D, len(schema["attrs"]) + 2) for _ in DISCRETE)
        self.semantic_hidden = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D))
        self.pair = nn.Sequential(
            nn.Linear(2 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, len(RELATIONS) + 4)
        )
        self.link_relation = nn.Embedding(len(RELATIONS), 64)
        self.link = nn.Sequential(nn.Linear(2 * D + 64, D), nn.GELU(), nn.Linear(D, 1))
        # Input and output text adapters necessarily differ in parameter count.
        # Do not let that alter initialization of the common modules.
        with torch.random.fork_rng(devices=[]):
            self.semantic_output = nn.Linear(D, dim)

        self.region_pair = pair_head(D)
        if cfg['global']['enabled']:
            self.global_contents = Contents(D, len(schema["object_labels"]))
            self.stats = nn.Linear(D, 1)

    def hierarchical(self, memory, pairs):
        regions = memory.node_embeddings[memory.region_rows]
        out = dict(
            region=self.contents(regions),
            region_pair_region_only=self.region_pair(region_features(regions, pairs)).float(),
        )
        if memory.global_valid:
            summary = memory.global_tokens.mean(0, keepdim=True)
            out['global'] = self.global_contents(summary)
            out['global_stats'] = F.softplus(self.stats(summary).float())
        return out

    def predict(self, z, endpoints):
        source, target = endpoints
        pair = self.pair(torch.cat((z[source], z[target]), 1)).float()
        x, valid = self.numeric(z).float().chunk(2, 1)
        semantic = self.semantic_output(self.semantic_hidden(z)).float()
        return dict(
            x=x,
            valid=valid,
            category=self.category(z).float(),
            kind=self.node_type(z).float(),
            categorical=[head(z).float() for head in self.attribute_decoder],
            semantic=F.normalize(semantic, dim=1),
            rel=pair[:, :-4],
            relative=pair[:, -4:],
        )

    def link_score(self, z, pairs, relation):
        source, target = pairs
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            features = torch.cat((z[source], z[target], self.link_relation(relation)), 1)
            return self.link(features).flatten()
