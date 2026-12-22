"""Learned object interactions and additive writes into the whole room vector."""

import torch
from torch import nn

from .data import KINDS
from .directory import memberships
from .map_index import DIRECT
from .spatial import SpatialBlock


def cluster(text, maximum):
    """Deterministic farthest-first initialization followed by Lloyd updates."""
    values = torch.unique(text, dim=0)
    if len(values) <= maximum:
        return values
    centers = [text.mean(0)]
    for _ in range(1, maximum):
        separation = torch.cdist(values, torch.stack(centers)).amin(1)
        centers.append(values[separation.argmax()])
    means = torch.stack(centers)
    for _ in range(8):
        labels = torch.cdist(text, means).argmin(1)
        update = torch.stack(
            [
                text[labels == i].mean(0) if (labels == i).any() else center
                for i, center in enumerate(means)
            ]
        )
        if torch.equal(update, means):
            break
        means = update
    return means


class Inventory(nn.Module):
    def __init__(self, schema, dim, cfg):
        super().__init__()
        count = len(schema["object_labels"])
        options = cfg["region_content"]
        hidden, width = cfg["hidden_dim"], cfg["memory_dim"]
        self.spatial = SpatialBlock(cfg)
        self.location = nn.Sequential(
            nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.semantic = nn.Linear(count, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.write = nn.Linear(count, width, bias=False)
        nn.init.orthogonal_(self.write.weight)
        self.modulate = nn.Linear(hidden, width)
        self.relative = nn.Linear(hidden, width, bias=False)
        self.gain = nn.Parameter(torch.ones(()))
        self.summary = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden))
        k = options["prototypes_per_class"]
        self.register_buffer("centers", torch.zeros(count, k, dim))
        self.register_buffer("active", torch.zeros(count, k, dtype=torch.bool))
        self.log_scale = nn.Parameter(torch.tensor(5.7))
        self.unknown = nn.Parameter(torch.tensor(-8.0))
        self.context = nn.Sequential(
            nn.LayerNorm(cfg["hidden_dim"]), nn.Linear(cfg["hidden_dim"], count)
        )

    @torch.no_grad()
    def fit(self, train):
        """Only training buildings define the vocabulary and its frozen prototypes."""
        if train.split != "train":
            raise ValueError("Prototype fitting requires training maps")
        examples = []
        targets = []
        for g in train.graphs.values():
            keep = g["kind"] == KINDS.index("object")
            examples.append(g["text"][keep].cpu().float())
            targets.append(g["label"][keep].cpu())
        examples, targets = torch.cat(examples), torch.cat(targets)
        self.active.zero_()
        for j, label in enumerate(train.schema["object_to_label"]):
            support = examples[targets == label]
            if not len(support):
                raise ValueError("Object without training evidence")
            centers = cluster(support, self.centers.shape[1])
            self.centers[j, : len(centers)].copy_(centers)
            self.active[j, : len(centers)] = True

    def probabilities(self, text, local):
        # The feature extractor sees no object labels or region targets.
        with torch.autocast(text.device.type, enabled=False):
            c = self.centers.flatten(0, 1)
            x = text.float()
            sq = x.square().sum(1, keepdim=True) + c.square().sum(1) - 2 * x @ c.T
            sq = sq.reshape(len(text), *self.active.shape).clamp_min(0)
            best = sq.masked_fill(~self.active[None], 1.0e3).amin(2)
            score = -self.log_scale.exp().clamp_max(1000) * best + self.context(
                local.float()
            )
            return torch.cat([score, self.unknown.expand(len(text), 1)], 1).softmax(1)[
                :, :-1
            ]

    def forward(self, view, index, h):
        members, owner = memberships(index)
        regions = index["region_rows"]
        r = len(regions)
        direct = (index["region_member_source"] & DIRECT) != 0
        take = direct & (view.kind[members] == KINDS.index("object"))
        obj, room = members[take], owner[take]
        prob = self.probabilities(view.text[obj], h[obj])
        origin = regions[room]
        xyz = view.coordinates[obj]
        valid = view.numeric_valid[obj, :3].all(1)
        known = valid & view.numeric_valid[origin, :3].all(1)
        delta = (xyz - view.coordinates[origin]).masked_fill(~known[:, None], 0)
        location = self.location(torch.cat([delta.float().asinh(), known[:, None]], 1))
        state = self.norm(h[obj] + self.semantic(prob) + location)
        interacted = self.spatial(state, xyz, valid, room, r)
        # Each instance modulates a dense semantic embedding before reduction.
        # Repeated objects can have different writes, even with identical text.
        gate = (self.modulate(interacted) + self.relative(location)).float().sigmoid()
        with torch.autocast(h.device.type, enabled=False):
            messages = self.write(prob) * (2 * gate)
            aggregate = messages.new_zeros((r, messages.size(1))).index_add(
                0, room, messages
            )
            signal = aggregate * self.gain * messages.size(1) ** 0.5
        return self.summary(signal), signal


class ContentReadout(nn.Module):
    """Learned projection from the entire room vector. No layout or instance index."""

    def __init__(self, dim, classes):
        super().__init__()
        self.read = nn.Linear(dim, classes)
        self.slope = nn.Parameter(torch.full((classes,), 14.0))
        self.intercept = nn.Parameter(torch.full((classes,), -5.0))

    def forward(self, c):
        with torch.autocast(c.device.type, enabled=False):
            raw = self.read(c.float() / c.size(1) ** 0.5)
            # Asymmetric extension of log1p keeps gradients for absent objects.
            logcount = torch.where(raw > 0, raw.clamp_min(0).log1p(), raw)
            return logcount * self.slope + self.intercept, logcount.clamp_min(0)
