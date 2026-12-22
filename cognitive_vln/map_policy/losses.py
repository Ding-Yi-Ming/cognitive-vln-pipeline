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


def losses(output, batch, settings=None):
    targets = batch.targets
    valid = targets["reliable"]
    stop = targets["stop"]
    pos = targets["positive"]
    if (stop & pos.any(-1)).any():
        raise ValueError("STOP and movement targets conflict")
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
    binary = None
    if valid.any():
        per_row = nn.functional.binary_cross_entropy_with_logits(
            output.stop_logit[valid].float(), stop[valid].float(), reduction="none"
        )
        stop_weights = weights
        if settings is not None:
            missed = weights.new_tensor(
                [
                    settings["correction_stop_weight"]
                    if row["label"].get("missed_stop")
                    else 1.0
                    for _, row in batch.records
                ]
            )
            stop_weights = weights * missed
        binary = (per_row * stop_weights[valid]).sum() / stop_weights[valid].sum()
    move = selection_loss(
        output.move_logits,
        batch.inputs["valid"],
        pos,
        valid & ~stop,
        weights,
        smoothing=settings["move_smoothing"] if settings is not None else 0.0,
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
