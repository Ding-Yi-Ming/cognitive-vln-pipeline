"""Learnable, order-independent pooling of room contents and relative positions."""

import torch
from torch import nn

from .data import KINDS
from .directory import memberships
from .map_index import DIRECT


def initial_basis(classes, dim):
    """Dense initialization, shared only at step zero by two trainable maps."""
    rng = torch.Generator().manual_seed(173)
    return nn.init.orthogonal_(torch.empty(classes, dim), generator=rng)


def spatial_basis(classes, dim):
    rng = torch.Generator().manual_seed(174)
    return torch.randint(2, (classes, dim), generator=rng).float().mul_(2).sub_(1)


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
        width = cfg["memory_dim"]
        self.semantic = nn.Parameter(initial_basis(count, width))
        self.spatial_keys = nn.Parameter(spatial_basis(count, width))
        self.position = nn.Sequential(
            nn.Linear(3, 64), nn.GELU(), nn.Linear(64, width), nn.LayerNorm(width)
        )
        k = options["prototypes_per_class"]
        self.register_buffer("centers", torch.zeros(count, k, dim))
        self.register_buffer("active", torch.zeros(count, k, dtype=torch.bool))
        self.log_scale = nn.Parameter(torch.tensor(5.7))
        self.unknown = nn.Parameter(torch.tensor(-8.0))
        self.context = nn.Sequential(
            nn.LayerNorm(cfg["hidden_dim"]), nn.Linear(cfg["hidden_dim"], count)
        )
        self.summary = nn.Linear(count, cfg["hidden_dim"], bias=False)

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
        with torch.autocast(h.device.type, enabled=False):
            count = prob.new_zeros((r, prob.size(1))).index_add(0, room, prob).log1p()
            origin = regions[room]
            mask = (view.numeric_valid[obj, :3] & view.numeric_valid[origin, :3]).all(1)
            delta = (view.coordinates[obj] - view.coordinates[origin]).float()
            # Combine each object's semantic distribution and position before
            # pooling. An object with missing geometry still contributes to count.
            values = (prob[mask] @ self.spatial_keys) * self.position(
                delta[mask].asinh()
            )
            spatial = values.new_zeros((r, values.size(1))).index_add(
                0, room[mask], values
            )
            support = prob.new_zeros(r).index_add(0, room, mask.float())
            spatial = spatial / support.clamp_min(1).sqrt()[:, None]
            return self.summary(count), count @ self.semantic, spatial


class ContentReadout(nn.Module):
    """Decode presence and counts from the entire learned room vector."""

    def __init__(self, dim, classes):
        super().__init__()
        self.read = nn.Linear(dim, classes, bias=False)
        with torch.no_grad():
            self.read.weight.copy_(initial_basis(classes, dim))
        self.slope = nn.Parameter(torch.full((classes,), 14.0))
        self.intercept = nn.Parameter(torch.full((classes,), -5.0))
        self.adjust = nn.Linear(dim, 2 * classes)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, c):
        with torch.autocast(c.device.type, enabled=False):
            mass = self.read(c.float()) / 3
            bias, scale = self.adjust(c.float()).chunk(2, 1)
            score = mass * self.slope + self.intercept + 0.1 * bias
            logcount = mass * (1 + 0.1 * scale.tanh())
            return score, logcount
