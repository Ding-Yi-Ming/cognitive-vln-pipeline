"""Training-only cross-modal teacher and paired policy supervision."""

import copy
from collections import defaultdict

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .alignment import unit
from .ce_data import episodes
from .config import directory, read
from .online import log_policy
from .waypoints import distribution_kl


def symmetric_contrast(a, b, targets):
    similarity = (a @ b.T) / 0.07
    return (
        F.cross_entropy(similarity, targets) + F.cross_entropy(similarity.T, targets)
    ) / 2


def alignment_loss(student, teacher, x, heat, landmarks):
    """Pool only in the loss, using the same soft labels as route imitation."""
    first = student["proposal_first"]
    same = (landmarks[:, None] == landmarks[None]).all(-1)
    starts = x["start"][first]
    rotation = x["initial_rotation"][first].flatten(1)
    same &= (starts[:, None] == starts[None]) & (
        rotation[:, None] == rotation[None]
    ).all(-1)
    targets = same.float() / same.sum(-1, keepdim=True)

    def pool(out, key):
        return unit((heat[:, None] @ out[key]).squeeze(1))

    pair = symmetric_contrast(pool(student, "path_view"), student["word_view"], targets)
    affinity = student["affinity"].masked_fill(
        ~student["proposal_logits"].isfinite(), -torch.inf
    )
    dense = distribution_kl(affinity, heat).mean()
    if teacher is None:
        return pair + dense
    global_views = (pool(teacher, "path_view").detach(), teacher["word_view"].detach())
    grounded = (pool(student, "grounded_path"), pool(student, "grounded_text"))
    distill = (
        sum(symmetric_contrast(a, b, targets) for a in grounded for b in global_views)
        / 4
    )
    return pair + dense + distill


def decision_distillation(student, teacher, batch, threshold):
    """Imitate high-quality alternate decisions at the same causal prefix."""
    valid = batch.inputs["valid"]
    target = log_policy(teacher, valid, threshold, 1).detach().exp()
    logp = log_policy(student, valid, threshold, 1)
    kl = F.kl_div(logp.masked_fill(~logp.isfinite(), 0), target, reduction="none").sum(
        -1
    )
    stop = batch.targets["stop"]
    correct_moves = (target[:, 2:] * batch.targets["positive"]).sum(-1)
    confidence = torch.where(stop, target[:, 0], correct_moves)
    return (kl * confidence).mean()


def alternate_words(data):
    if data.split != "train":
        raise ValueError("Only training demonstrations may supply alternate commands")
    roster = read(directory(data.c) / "train-episodes.json")
    trajectories = {
        (scene, task["id"]): task["trajectory"]
        for scene, tasks in episodes(data.c, "train").items()
        for task in tasks
    }
    groups = defaultdict(dict)
    for scene, segments in data.segments.items():
        for segment in segments:
            x = segment.samples[0]
            if x["t"] != 0:
                continue
            entry = roster[segment.eid]
            if (
                entry["scene"] != scene
                or x["start"] != entry["start"]
                or not entry["node_ids"]
            ):
                raise ValueError("Incorrect training trajectory")
            identity = (
                scene,
                trajectories[scene, segment.eid],
                x["start"],
                tuple(x["initial_rotation"]),
                tuple(entry["node_ids"]),
            )
            groups[identity][segment.eid] = segment.words
    choices = {}
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("Expected multiple human wordings per training route")
        for eid in group:
            choices[eid] = [tokens for key, tokens in group.items() if key != eid]
    return choices


class MovingTeacher:
    def __init__(self, net, training, threshold):
        self.alternatives = alternate_words(training)
        self.threshold = threshold
        self.momentum = training.c["training"]["teacher_momentum"]
        self.model = copy.deepcopy(net).requires_grad_(False).eval()
        self.model.history.gru.flatten_parameters()

    @torch.no_grad()
    def update(self, net):
        torch._foreach_lerp_(
            list(self.model.parameters()), list(net.parameters()), 1 - self.momentum
        )

    @torch.no_grad()
    def predict(self, m, batch, epoch):
        # One independent wording per segment. Row order, pose, traversed
        # edges and the permutation of legal moves remain identical.
        x = batch.inputs
        first = x["episode"].unique_consecutive(return_counts=True)[1]
        indices = (first.cumsum(0) - first).tolist()
        options = [self.alternatives[batch.records[i][0]] for i in indices]
        tokens = [group[(epoch - 1) % len(group)] for group in options]
        words = pad_sequence(tokens, batch_first=True)
        mask = (
            torch.arange(words.shape[1])[None, :]
            < torch.tensor([len(t) for t in tokens])[:, None]
        )
        device = m.xyz.device
        return self.model(m, dict(x, words=words.to(device), mask=mask.to(device)))
