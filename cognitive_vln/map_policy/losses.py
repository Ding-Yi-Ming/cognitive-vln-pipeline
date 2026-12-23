import torch
from torch import nn

from .proposals import route_log_probs


def selection_loss(logits, valid, positives, supervised, weights=None, smoothing=0.0):
    if (positives & ~valid).any():
        raise ValueError("Positive on a padded entry")
    rows = supervised & positives.any(-1)
    if not rows.any():
        return None
    x = logits[rows].float().masked_fill(~valid[rows], -torch.inf)
    loss = x.logsumexp(-1) - x.masked_fill(~positives[rows], -torch.inf).logsumexp(-1)
    if smoothing:
        # Smooth the probability of the whole valid expert set without choosing
        # a preferred member or counting padding as a possible alternative.
        negative = valid[rows] & ~positives[rows]
        mixed = negative.any(-1)
        safe = negative | (~mixed[:, None] & valid[rows])
        other = x.logsumexp(-1) - x.masked_fill(~safe, -torch.inf).logsumexp(-1)
        loss = loss.lerp(other, smoothing)
    if weights is None:
        return loss.mean()
    return (loss * weights[rows]).sum() / weights[rows].sum()


def sample_weights(batch, settings):
    stop = batch.targets["stop"]
    weights = torch.ones_like(stop, dtype=torch.float32)
    if settings is not None:
        weights = weights.new_tensor(
            [
                settings["correction_weight"]
                if row["label"].get("correction")
                else settings["repeat_stop_weight"]
                if row["label"].get("repeat_stop")
                else 1.0
                for _, row in batch.records
            ]
        )
    return weights


def losses(output, batch, settings=None):
    targets = batch.targets
    valid = targets["reliable"]
    stop = targets["stop"]
    pos = targets["positive"]
    if (stop & pos.any(-1)).any():
        raise ValueError("STOP and movement targets conflict")
    weights = sample_weights(batch, settings)
    binary = None
    if valid.any():
        per_row = nn.functional.binary_cross_entropy_with_logits(
            output.stop_logit[valid].float(), stop[valid].float(), reduction="none"
        )
        binary = (per_row * weights[valid]).sum() / weights[valid].sum()
    move = selection_loss(
        output.move_logits,
        batch.inputs["valid"],
        pos,
        valid & ~stop,
        weights,
    )
    if move is not None and settings is not None:
        move = move + settings["first_move_weight"] * paired_first_moves(
            output.move_logits, batch
        )
    return binary, move


def paired_first_moves(logits, batch):
    """Separate two instructions only if their valid first action sets are disjoint."""
    pairs = []
    starts = []
    for i, (_, sample) in enumerate(batch.records):
        label = sample["label"]
        if sample["t"] or not label["positive"] or label.get("correction"):
            continue
        pose = (sample["start"], tuple(sample["initial_rotation"]))
        pos = {sample["rows"][j] for j in label["positive"]}
        for j, other, targets in starts:
            if pose == other and pos.isdisjoint(targets):
                pairs.extend(((i, j), (j, i)))
        starts.append((i, pose, pos))
    if not pairs:
        return logits.new_zeros(())
    left, right = torch.tensor(pairs, device=logits.device).T
    ids = batch.inputs["candidates"]
    positive = batch.targets["positive"]
    # Candidate permutations are independent for every example.
    elsewhere = (ids[left, :, None] == ids[right, None, :]) & positive[right, None, :]
    better = logits[left].masked_fill(~positive[left], -torch.inf).logsumexp(-1)
    worse = logits[left].masked_fill(~elsewhere.any(-1), -torch.inf).logsumexp(-1)
    return nn.functional.softplus(worse - better).mean()


def path_supervision(m, plan, batch, settings):
    """Score one joint path. Sparse auxiliary traces only certify the endpoint."""
    pred = plan["path_logp"]
    labels = [row["label"] for _, row in batch.records]
    goal = m.centers.new_tensor([y["route"][-1] for y in labels])
    distance = m.travel[goal].float().repeat(1, 2)
    error = distance
    if "suffix" in labels[0]:
        suffix = m.centers.new_tensor([y["suffix"] for y in labels])
        delta = m.xyz[plan["paths"]] - m.xyz[suffix][:, None]
        error = error + delta.norm(dim=-1)[:, :, :-1].mean(-1)
    # A displaced trajectory may no longer reach any center near the goal.
    # Do not supervise an impossible route, still supervise its legal actions.
    valid = pred.isfinite() & distance.isfinite()
    mask = valid.any(-1)
    heat = (-error / 0.75).masked_fill(~valid, -1e9)
    target = route_log_probs(heat, plan["lengths"]).exp()
    safe = pred.masked_fill(~valid, 0)
    weights = sample_weights(batch, settings) * mask
    kl = (target * (target.clamp_min(1e-12).log() - safe)).sum(-1)
    return (kl * weights).sum() / weights.sum().clamp_min(1)


def outcome_loss(plan, batch, settings):
    y = batch.targets["outcome"]
    keep = y >= 0
    losses = nn.functional.binary_cross_entropy_with_logits(
        plan["outcome"], y.clamp_min(0), reduction="none"
    )
    # Balance positions, independent of how densely each room is sampled.
    current = losses[:, 0]
    future = (losses[:, 1:] * keep[:, 1:]).sum(-1) / keep[:, 1:].sum(-1).clamp_min(1)
    weights = sample_weights(batch, settings) * keep[:, 0]
    value = (current + future) / (1.0 + keep[:, 1:].any(-1).float())
    return (value * weights).sum() / weights.sum().clamp_min(1)
