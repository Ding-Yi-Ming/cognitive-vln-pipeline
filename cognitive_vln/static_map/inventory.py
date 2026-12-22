"""Training-only prototype fit and per-object semantic input features."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import KINDS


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
        self.write = nn.Linear(count, cfg["hidden_dim"], bias=False)
        nn.init.orthogonal_(self.write.weight)
        k = cfg["prototypes_per_class"]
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

    def forward(self, view, h):
        # Object rows only. All propagation uses the same whole-building blocks.
        rows = (view.kind == KINDS.index("object")).nonzero().flatten()
        prob = self.probabilities(view.text[rows], h[rows])
        semantic = self.write(prob) * h.size(1) ** 0.5
        return h.index_add(0, rows, semantic.to(h.dtype))


class ContentReadout(nn.Module):
    """Presence logits and log counts both read the shared region node."""

    def __init__(self, dim, classes):
        super().__init__()
        self.read = nn.Linear(dim, 2 * classes)

    def forward(self, c):
        with torch.autocast(c.device.type, enabled=False):
            logits, raw = self.read(c.float()).chunk(2, dim=-1)
            return logits, F.softplus(raw)
