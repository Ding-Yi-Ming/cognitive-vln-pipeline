"""Message passing on the physical room graph, adapted from GRASS (ICLR 2025).

All-pairs communication is cheap on a single floor plan. Information can move
across multiple hops, but a message never creates a navigable shortcut.
"""

import torch
from torch import nn
from torch.nn import functional as F


def connectivity(index):
    """Read passages from the structural directory, without supervision tensors."""
    rows = index["region_rows"]
    base = index["base_region_mask"]
    n = len(rows)
    owner, other, _ = index["region_passage_index"]
    ids = rows.new_full((len(index["node_region_ptr"]) - 1,), -1)
    ids[rows] = torch.arange(n, device=rows.device)
    target = ids[other]
    direct = target >= 0
    adj = rows.new_zeros((n, n), dtype=torch.bool)
    adj[owner[direct], target[direct]] = True
    # A portal is traversable only between exactly two distinct base rooms.
    portal = ~direct
    unique, col = other[portal].unique(return_inverse=True)
    incidence = adj.new_zeros((n, len(unique)))
    incidence[owner[portal], col] = True
    valid = (incidence.sum(0) == 2) & (incidence[base].sum(0) == 2)
    links = (incidence & valid).float()
    adj = adj | adj.T | ((links @ links.T) > 0)
    return (adj & base[:, None] & base[None, :]).fill_diagonal_(False)


def walks(adj, steps):
    degree = adj.float().sum(-1, keepdim=True)
    transition = adj.float() / degree.clamp_min(1)
    powers = [transition]
    for _ in range(steps - 1):
        powers.append(powers[-1] @ transition)
    return torch.stack(powers, -1), degree


class PassageLayer(nn.Module):
    """Per-channel additive edge attention with alternating edge directions."""

    def __init__(self, width, dropout):
        super().__init__()
        self.node = nn.Linear(width, 4 * width)
        self.edge = nn.Linear(width, 3 * width)
        self.node_out = nn.Linear(width, width)
        self.edge_out = nn.Linear(width, width)
        self.node_norm = nn.LayerNorm(width)
        self.edge_norm = nn.LayerNorm(width)
        self.dropout = dropout

    def forward(self, nodes, edge, visible):
        keep, send, src, dst = self.node(nodes).chunk(4, -1)
        relation, value, logits = self.edge(edge).chunk(3, -1)
        # Rows receive from columns. Always allow self-attention.
        logits = logits.float().masked_fill(~visible[..., None], -torch.inf)
        weights = F.dropout(logits.softmax(1), self.dropout, training=self.training)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
        message = (weights * (send[None, :] + value)).sum(1)
        x = self.node_norm(nodes + 0.2 * self.node_out(F.mish(keep + message)))
        update = self.edge_out(F.mish(relation + src[None, :] + dst[:, None]))
        edge = self.edge_norm(edge + 0.2 * update)
        return x, edge.transpose(0, 1)


class PassageEncoder(nn.Module):
    def __init__(self, dim, settings, dropout):
        super().__init__()
        self.steps = settings["walk_steps"]
        width = settings["walk_width"]
        self.state = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.structure = nn.Linear(self.steps + 1, width)
        self.pair = nn.Linear(2 * self.steps, width)
        self.layers = nn.ModuleList(
            PassageLayer(width, dropout) for _ in range(settings["walk_layers"])
        )
        self.output = nn.Linear(width, dim, bias=False)
        # Start near the pretrained topology and update the original trunk as well.
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, state, index):
        if not len(state):
            return state
        with torch.autocast(state.device.type, enabled=False):
            prob, degree = walks(connectivity(index), self.steps)
            visible = (prob.sum(-1) > 0).fill_diagonal_(True)
            # Compress the range without losing the exact zeros for unreachable pairs.
            enc = (prob * 100).log1p()
            diag = enc.diagonal(dim1=0, dim2=1).T
            features = torch.cat([diag, degree.log1p()], -1)
        nodes = self.state(state) + self.structure(features)
        edge = self.pair(torch.cat([enc, enc.transpose(0, 1)], -1))
        for layer in self.layers:
            nodes, edge = layer(nodes, edge, visible)
        aggregate = (edge * visible[..., None]).sum(1) / visible.sum(1, keepdim=True)
        residual = self.output(nodes + 0.2 * aggregate)
        rms = state.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()
        return state + self.scale * rms * residual * (degree > 0)


def branch_loss(topology, pairs):
    """Training only. Given a goal two or three rooms away, rank exits.

    For these two distances the existing supervision distinguishes *all*
    shortest next hops exactly, including ties. Ignore trivial junctions.
    """
    a, b = pairs["pairs"]
    n = len(topology)
    distance = a.new_full((n, n), 5)
    distance[a, b] = pairs["bucket"] + 1
    distance[b, a] = pairs["bucket"] + 1
    start, goal = torch.where((distance == 2) | (distance == 3))
    valid = distance[start] == 1
    good = valid & (distance[goal] == distance[start, goal, None] - 1)
    use = good.any(-1) & (valid & ~good).any(-1)
    # Only memory vectors supply scores. Targets define the training examples.
    z = F.normalize(topology.float(), dim=-1)
    logits = (z @ z.T)[goal] / 0.07
    scores = logits.masked_fill(~valid, -torch.inf).masked_fill(~use[:, None], 0)
    positive = scores.masked_fill(~good, -torch.inf).masked_fill(~use[:, None], 0)
    loss = scores.logsumexp(-1) - positive.logsumexp(-1)
    return loss.sum() / use.sum().clamp_min(1), use.sum()
