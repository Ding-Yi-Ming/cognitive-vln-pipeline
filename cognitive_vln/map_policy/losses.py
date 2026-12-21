import torch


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
    mask = batch.inputs["valid"]
    valid = torch.nn.functional.pad(mask, (0, 1), value=True)
    pos = batch.targets["positive"]
    rows = pos.any(-1)
    select = selection_loss(output.logits, valid, pos, rows)
    reg = batch.targets["region"]
    region = selection_loss(
        output.diagnostics["region_scores"], torch.ones_like(reg), reg, rows
    )
    return select, region
