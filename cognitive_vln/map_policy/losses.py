import torch
from torch import nn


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


def _relative_entropy(scores, target, valid):
    # Empty support is ignored by the caller. Keep the entire backward pass finite.
    logp = scores.float().masked_fill(~valid, -1e9).log_softmax(-1)
    return (target * (target.clamp_min(1e-30).log() - logp)).sum(-1)


def _route_loss(scores, distance, weights):
    valid = scores.isfinite() & distance.isfinite()
    target = (-distance / 0.75).masked_fill(~valid, -1e9).softmax(-1) * valid
    # Normalize predictions over all reachable alternatives, including those
    # to which the expert has assigned zero mass.
    kl = _relative_entropy(scores, target, scores.isfinite())
    weights = weights.expand_as(kl) * valid.any(-1)
    return (kl * weights).sum() / weights.sum().clamp_min(1)


def path_supervision(m, plan, batch, settings):
    """Match the same ordered demonstration at the start and after each arrival."""
    target = m.centers.new_tensor([row["label"]["route"] for _, row in batch.records])
    weights = sample_weights(batch, settings)
    distance = m.travel[target].float()
    first = plan["proposal_first"]
    delta = m.xyz[plan["proposal_paths"].long()] - m.xyz[target[first]][:, None]
    error = distance[first, -1] + delta[:, :, :-1].norm(dim=-1).mean(-1)
    whole = _route_loss(plan["proposal_logits"], error, weights[first])
    stages = _route_loss(plan["route_logits"], distance, weights[:, None])
    return (whole + stages) / 2


def progress_loss(plan, batch, settings):
    """Supervise the four ordered route points using the prefix at this decision."""
    scores = plan["traversed_logits"].float()
    target = scores.new_tensor([row["label"]["traversed"] for _, row in batch.records])
    loss = nn.functional.binary_cross_entropy_with_logits(
        scores, target, reduction="none"
    ).mean(-1)
    weights = sample_weights(batch, settings)
    return (loss * weights).sum() / weights.sum().clamp_min(1)


def outcome_loss(plan, batch, settings):
    """Only hypothetical arrivals. Current STOP has exactly one target."""
    y = batch.targets["outcome"][:, 1:]
    logits = plan["outcome"][:, 1:]
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, y.clamp_min(0), reduction="none"
    )
    pos, neg = y == 1, y == 0
    # First average inside each class, then over states with certified targets.
    value = (losses * pos).sum(-1) / pos.sum(-1).clamp_min(1)
    value += (losses * neg).sum(-1) / neg.sum(-1).clamp_min(1)
    classes = pos.any(-1).float() + neg.any(-1).float()
    weights = sample_weights(batch, settings) * (classes > 0)
    return (value / classes.clamp_min(1) * weights).sum() / weights.sum().clamp_min(1)


def retention_loss(output, reference, batch, settings, threshold):
    """Preserve decisions only where the starting policy agrees with an expert."""
    target = batch.targets
    valid = batch.inputs["valid"]
    positive = target["positive"]
    stop = target["stop"]
    with torch.no_grad():
        correct = (reference.stop_logit.sigmoid() >= threshold) == stop
        if valid.size(1):
            chosen = reference.move_logits.argmax(1, keepdim=True)
            correct &= stop | positive.gather(1, chosen).squeeze(1)
        else:
            correct &= stop
        weights = sample_weights(batch, settings) * correct * target["reliable"]
        p = reference.stop_logit.float().sigmoid()
    # KL for Bernoulli STOP and the conditional choice of a legal destination.
    bce = nn.functional.binary_cross_entropy_with_logits
    kl = bce(output.stop_logit.float(), p, reduction="none") - bce(
        reference.stop_logit.float(), p, reduction="none"
    )
    if valid.size(1):
        q = reference.move_logits.float().masked_fill(~valid, -1e9).softmax(-1) * valid
        kl = kl + _relative_entropy(output.move_logits, q, valid) * (~stop)
    return (kl * weights).sum() / weights.sum().clamp_min(1)
