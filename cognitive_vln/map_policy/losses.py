import torch
from torch import nn


def selection_loss(logits, valid, positives, supervised):
    if (positives & ~valid).any():
        raise ValueError("Positive on a padded entry")
    rows = supervised & positives.any(-1)
    if not rows.any():
        return None
    x = logits[rows].float().masked_fill(~valid[rows], -torch.inf)
    return (
        x.logsumexp(-1) - x.masked_fill(~positives[rows], -torch.inf).logsumexp(-1)
    ).mean()


def losses(output, batch):
    targets = batch.targets
    valid = targets["reliable"]
    stop = targets["stop"]
    pos = targets["positive"]
    if (stop & pos.any(-1)).any():
        raise ValueError("STOP and movement targets conflict")
    binary = (
        nn.BCEWithLogitsLoss()(output.stop_logit[valid].float(), stop[valid].float())
        if valid.any()
        else None
    )
    move = selection_loss(output.move_logits, batch.inputs["valid"], pos, valid & ~stop)
    return binary, move
