"""Compare evidence after two proposed walks part ways. All labels stay outside the model."""
import torch
from torch import nn
from torch.nn import functional as F

from keypoint_layers import mlp
from keypoint_ranking import ranking_loss


def unpack(x):
    """Restore the original batch geometry even for very long and tied routes."""
    real = x["paths"].any(1)
    # Use an integer gather instead of indexing padded queries with -1.
    lookup = (real.flatten().long().cumsum(0) - 1).clamp_min(0).view_as(real)
    return {k: x[k][lookup] for k in ("hidden", "objects", "motion")} | {
        "paths": x["paths"], "last": x["last"]}


def suffixes(paths, last):
    """Physical trie nodes are in parent-before-child order, even after reconvergence."""
    own, rival = paths[:, :, None], paths[:, None, :]
    shared = own & rival
    branch = own & ~rival
    # When A ends exactly where B continues, A's action is STOP at the fork.
    terminal = torch.arange(paths.shape[-1], device=paths.device) == last[..., None]
    suffix = branch | terminal[:, :, None]
    # Tree IDs need not be consecutive along a path.
    ids = torch.arange(paths.shape[-1], device=paths.device)
    joint = torch.where(shared, ids, 0).amax(-1)
    first = torch.where(suffix, ids, paths.shape[-1]).amin(-1)
    return suffix, joint, first


class BranchChoice(nn.Module):
    """Compare what different moves and endings contribute after a common history."""

    def __init__(self, hidden, width=64):
        super().__init__()
        self.read = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.landmarks = mlp(11, 32, 16)
        self.step = mlp(width + 16 + 8, width, width)
        self.query = nn.Linear(3 * width, width)
        self.relation = mlp(4 * width, width, 1)
        # No ranking change until there has been a gradient step.
        nn.init.zeros_(self.relation[-1].weight)
        nn.init.zeros_(self.relation[-1].bias)

    def forward(self, hidden, motion, objects, paths, last):
        # A mention is informative only when the corresponding instance was observed.
        hits = objects[..., :1]
        evidence = (self.landmarks(objects) * hits).sum(2) / hits.sum(2).clamp_min(1.)
        state = self.read(hidden.float())
        events = state + self.step(torch.cat((state, evidence, motion), -1))
        suffix, joint, first = suffixes(paths, last)
        owners = torch.arange(len(hidden), device=last.device)[:, None, None]
        context, arrival = events[owners, joint], events[owners, first]
        end = events[owners, last[:, :, None]].expand_as(context)
        rival = end.transpose(1, 2)
        query = self.query(torch.cat((context, end, rival), -1))
        # Each ordered pair reads only its own branch, up to and including STOP.
        affinity = torch.einsum("bijd,btd->bijt", query, events).float() / query.size(-1)**.5
        weights = affinity.masked_fill(~suffix, -torch.inf).softmax(-1)
        read = torch.einsum("bijt,btd->bijd", weights, events)
        value = self.relation(torch.cat((arrival - context, read, end, rival), -1)).squeeze(-1).float()
        preference = value - value.transpose(1, 2)
        # Repeated identical paths have the same terminal trie ID. Together
        # they receive one vote. Different histories ending at one site remain distinct.
        same = last[:, :, None] == last[:, None, :]
        votes = (~same).float() / same.sum(1)[:, None, :]
        return (votes * preference).sum(-1) / votes.sum(-1).clamp_min(1.)


class WalkReadout(nn.Module):
    """The original STOP readout, optionally with a learned comparison for the study."""

    def __init__(self, snapshot, compare):
        super().__init__()
        model = snapshot["model"]
        d = model["hidden_dim"]
        self.predict = nn.Sequential(nn.LayerNorm(d), mlp(d, snapshot["width"], 1, model["dropout"]))
        self.predict.load_state_dict(snapshot["predict"], strict=True)
        self.comparison = BranchChoice(d) if compare else None

    def forward(self, x):
        steps = self.predict(x["hidden"]).squeeze(-1).float()
        scores = steps.gather(1, x["last"])
        if self.comparison is not None:
            scores = scores + self.comparison(**x)
        return scores, steps


def walk_loss(scores, steps, y, calibration):
    """Use the deployed first-proposal preference, fitted on training buildings only."""
    scale, bonus = calibration.unbind()
    first = torch.arange(scores.shape[-1], device=scores.device) == 0
    final = ranking_loss(scale * scores + bonus * first, y["labels"], y["keep"], listwise=True)
    terms = F.binary_cross_entropy_with_logits(steps, y["prefix"].float(), reduction="none")
    mask = y["supervise"]
    per_task = (terms * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return final + .25 * per_task.mean()
