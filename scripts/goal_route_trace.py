"""Read-only proposals from an existing forward pass. No validation goals enter this module."""

from contextlib import contextmanager

import torch

from keypoint_plan import decision_geometry, destination_choice


def proposals(index, scores, direct, radius, *, limit=5):
    """Choose the deployed mode first, suppress neighbours in either direction."""
    _, near = decision_geometry(index, scores.device, radius)
    remaining = scores.isfinite()
    if limit < 1 or not remaining.any(1).all() or len(direct) != len(scores):
        raise ValueError("Missing legal departure or horizon")
    # Match the subset used by plan() for direct terminal dispatches.
    picks = torch.empty(len(scores), dtype=torch.long, device=scores.device)
    for mask in (direct, ~direct):
        if mask.any():
            picks[mask] = destination_choice(scores[mask], near)
    columns = [picks]
    with torch.autocast(scores.device.type, enabled=False):
        mass = scores.float().softmax(1) @ near.T
        for _ in range(1, limit):
            # Suppress in both directions because the graph can be asymmetric.
            remaining &= ~(near[picks].bool() | near.T[picks].bool())
            best = mass.masked_fill(~remaining, -torch.inf).amax(1, keepdim=True)
            ties = remaining & (mass == best)
            picks = scores.masked_fill(~ties, -torch.inf).argmax(1)
            columns.append(picks.masked_fill(~remaining.any(1), -1))
    return [[int(index.rows[c]) for c in row if c >= 0]
            for row in torch.stack(columns, 1).tolist()]


@contextmanager
def capture_decisions(model):
    """Save references during execution. Summarize only after all actions are fixed."""
    if model.training or hasattr(model, "recorded_decisions"):
        raise ValueError("Decision recording needs a single inference pass")
    model.recorded_decisions = []
    try:
        yield model.recorded_decisions
    finally:
        del model.recorded_decisions


def summarize(memory, radius, runs, decisions):
    active = [r for r in runs if r.get("policy_calls")]
    result = {r["episode"]: [] for r in runs}
    for step, (owners, here, scores, horizon) in enumerate(decisions):
        final = horizon == step + 1
        choices = proposals(memory.index, scores, final, radius)
        for i, pose, picks, size in zip(owners.tolist(), here.tolist(), choices,
                                         horizon.tolist(), strict=True):
            run = active[i]
            seq = result[run["episode"]]
            node = memory.ids[memory.index.rows[pose]]
            expected = run["departure_plan"][step-1] if step else run["nodes"][0]
            goals = [memory.ids[p] for p in picks]
            if node != expected or len(seq) != step or size < step+1:
                raise ValueError("Observed pose differs from executed plan")
            seq.append(dict(here=node, final=size == step+1, length=size, goals=goals))
    for run in active:
        seq = result[run["episode"]]
        if (not seq or not seq[-1]["final"] or seq[-1]["goals"][0] != run["nodes"][-1]
                or any(d["final"] for d in seq[:-1])):
            raise ValueError("Recorded and executed final decisions disagree")
    return result
