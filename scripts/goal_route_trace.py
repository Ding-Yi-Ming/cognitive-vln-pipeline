"""Read-only proposals from an existing forward pass. No validation goals enter this module."""

from contextlib import contextmanager

import torch

from goal_route_hypotheses import endpoints
from keypoint_plan import decision_geometry


def proposals(index, scores, direct, radius, *, limit=5):
    """Read the prior modes for pre-comparison training diagnostics."""
    _, near = decision_geometry(index, scores.device, radius)
    if limit < 1 or not scores.isfinite().any(1).all() or len(direct) != len(scores):
        raise ValueError("Missing legal departure or horizon")
    ids, valid, _ = endpoints(scores, near, limit)
    return [[int(index.rows[c]) for c in row if c >= 0]
            for row in ids.masked_fill(~valid, -1).tolist()]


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
    for step, (owners, here, horizon, joint) in enumerate(decisions):
        details = [{} for _ in range(len(owners))]
        # Report actual walks in posterior order. Never re-propose endpoints
        # from the pre-interaction belief after executing a different one.
        ends, prior, posterior, routes = joint
        choices = []
        for j, (ids, base, votes, walks) in enumerate(zip(
                ends.tolist(), prior.tolist(), posterior.tolist(), routes.tolist(), strict=True)):
            order = sorted((i for i, c in enumerate(ids) if c >= 0), key=lambda i: -votes[i])
            choices.append([int(memory.index.rows[ids[i]]) for i in order])
            details[j] = dict(prior_order=order, prior=[base[i] for i in order],
                              posterior=[votes[i] for i in order],
                              walks=[[memory.ids[memory.index.rows[c]] for c in walks[i][step:]
                                      if c >= 0] for i in order])
        for i, pose, picks, size, extra in zip(owners.tolist(), here.tolist(), choices,
                                                horizon.tolist(), details, strict=True):
            run = active[i]
            seq = result[run["episode"]]
            node = memory.ids[memory.index.rows[pose]]
            expected = run["departure_plan"][step-1] if step else run["nodes"][0]
            goals = [memory.ids[p] for p in picks]
            if node != expected or len(seq) != step or size < step+1:
                raise ValueError("Observed pose differs from executed plan")
            walks = extra["walks"]
            action = run["nodes"][-1] if size == step+1 else run["departure_plan"][step]
            if ([w[-1] for w in walks] != goals or len(walks[0]) != size-step
                    or walks[0][0] != action or len(set(goals)) != len(goals)):
                raise ValueError("Route comparison differs from executed action")
            seq.append(dict(here=node, final=size == step+1, length=size, goals=goals, **extra))
    for run in active:
        seq = result[run["episode"]]
        if (not seq or not seq[-1]["final"] or seq[-1]["goals"][0] != run["nodes"][-1]
                or any(d["final"] for d in seq[:-1])):
            raise ValueError("Recorded and executed final decisions disagree")
    return result
