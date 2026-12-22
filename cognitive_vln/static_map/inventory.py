"""Object evidence and compact room-relative instance positions in the C vector."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import KINDS
from .directory import memberships
from .map_index import DIRECT

KEY_WIDTH = 8
SLOT_WIDTH = KEY_WIDTH + 3


def layout(dim, classes, maximum):
    slots = min(maximum, (dim - classes - 2) // SLOT_WIDTH)
    if slots < 1 or not classes:
        raise ValueError("Insufficient room memory for the training vocabulary")
    return dim - classes - slots * SLOT_WIDTH, slots


def codebook(classes):
    # Shared, fixed unit vectors. A mixture encodes uncertainty, zero denotes padding.
    rng = torch.Generator().manual_seed(173)
    return F.normalize(torch.randn(classes, KEY_WIDTH, generator=rng), dim=1)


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
        self.free, self.slots = layout(
            cfg["memory_dim"], count, options["spatial_slots"]
        )
        k = options["prototypes_per_class"]
        self.register_buffer("centers", torch.zeros(count, k, dim))
        self.register_buffer("active", torch.zeros(count, k, dtype=torch.bool))
        self.register_buffer("keys", codebook(count))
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
            keys = prob @ self.keys
            values = torch.cat([keys, delta.asinh()], 1)
            # Stable grouping by room, nearest member first, canonical ties.
            order = torch.where(mask)[0]
            for key in (view.object_order[obj], delta.square().sum(1), room):
                order = order[key[order].argsort(stable=True)]
            group = room[order]
            starts = torch.searchsorted(group, group)
            offset = torch.arange(len(group), device=h.device) - starts
            keep = offset < self.slots
            cells = group[keep] * self.slots + offset[keep]
            saved = prob.new_zeros((r * self.slots, SLOT_WIDTH)).index_copy(
                0, cells, values[order[keep]]
            )
            packed = saved.reshape(r, self.slots * SLOT_WIDTH)
        # No truncation in the inventory. Only instance locations have a capacity.
        return self.summary(count), count, packed


class ContentReadout(nn.Module):
    """Decode the pooled evidence and learn a residual calibration from C alone."""

    def __init__(self, dim, classes, maximum):
        super().__init__()
        self.offset, _ = layout(dim, classes, maximum)
        self.classes = classes
        self.slope = nn.Parameter(torch.full((classes,), 14.0))
        self.intercept = nn.Parameter(torch.full((classes,), -5.0))
        self.adjust = nn.Linear(self.offset, 2 * classes)

    def forward(self, c):
        mass = c[:, self.offset : self.offset + self.classes] / 3
        bias, scale = self.adjust(c[:, : self.offset]).float().chunk(2, 1)
        score = mass * self.slope + self.intercept + 0.1 * bias
        logcount = mass * (1 + 0.1 * scale.tanh())
        return score.float(), logcount.float()
