"""Training-only agreement between descriptions of the same physical itinerary."""
import math
import re
from collections import Counter, defaultdict

import torch


# The training loader constructs rewrites only by replacing the text of a
# verified demo. Keep the R2R and English RxR namespaces separate.
_DESCRIPTION = re.compile(r"(?:rewrite/)?(rxr/)?[0-9]+")


def _key(demo, stops):
    match = _DESCRIPTION.fullmatch(demo.eid)
    if not match or not demo.samples or len(demo.route) < 2:
        return None
    first = demo.samples[0]
    route = tuple(demo.route)
    sites = frozenset(stops.get(demo.eid, ()))
    if (not demo.scene or first.get("t") != 0 or first.get("node") != route[0]
            or first.get("start") != route[0] or route[-1] not in sites
            or not demo.cost or not 0 < demo.cost[0] < len(route)):
        return None
    xyz = tuple(first.get("position", ()))
    q = tuple(first.get("initial_rotation", ()))
    if (len(xyz) != 3 or len(q) != 4 or tuple(first.get("rotation", ())) != q
            or not all(math.isfinite(x) for x in xyz + q)
            or abs(sum(x*x for x in q) - 1.) > 1.e-4):
        return None
    return match[1], demo.scene, xyz, q, route, sites, demo.cost[0]


def agreement_pairs(demos, stops, device):
    """Return a symmetric B x B bool mask without self pairs, before graph capture."""
    occurrences = Counter(d.eid for d in demos)
    groups = defaultdict(list)
    for i, d in enumerate(demos):
        if occurrences[d.eid] != 1:
            continue
        key = _key(d, stops)
        if key is not None:
            groups[key].append(i)
    n = len(demos)
    mask = [[False] * n for _ in demos]
    for group in groups.values():
        for i in group:
            for j in group:
                mask[i][j] = i != j
    return torch.tensor(mask, dtype=torch.bool, device="cpu").reshape(n, n).to(
        device, non_blocking=True
    )


def _probabilities(logits):
    # Negative infinity denotes an unavailable option. Reject a whole row on
    # NaN, positive infinity or empty support, before softmax and its backward.
    x = logits.float()
    finite = x.isfinite()
    valid = finite.any(1) & (finite | x.isneginf()).all(1)
    probabilities = x.masked_fill(~valid[:, None], 0.).softmax(1)
    compatible = (finite[:, None, :] == finite[None, :, :]).all(-1)
    return probabilities, compatible & valid[:, None] & valid[None, :]


def _divergence(probabilities, members, size):
    # The generalized Jensen-Shannon divergence is the mean KL to the group
    # centroid. Scale by log(group size) to keep the same bound for every group.
    centroid = (members @ probabilities) / size[:, None]
    tiny = torch.finfo(probabilities.dtype).tiny
    delta = probabilities.clamp_min(tiny).log() - centroid.clamp_min(tiny).log()
    return (probabilities * delta).sum(1) / size.clamp_min(2).log()


def agreement_loss(destination_logits, count_logits, pairs):
    """Mean normalized JS in [0, 1], equal weight per group and per decision.

    The fixed-size mask is a graph input. No host reads, dynamic index lists,
    or draws from the denoising process are needed, even for an empty mask.
    """
    n = destination_logits.size(0)
    if (destination_logits.ndim != 2 or count_logits.ndim != 2 or count_logits.size(0) != n
            or pairs.shape != (n, n) or pairs.dtype != torch.bool):
        raise ValueError("Expected two batched logits and a square boolean pair mask")
    with torch.autocast(destination_logits.device.type, enabled=False):
        goals, goal_ok = _probabilities(destination_logits)
        counts, count_ok = _probabilities(count_logits)
        related = pairs & pairs.T & goal_ok & count_ok
        members = (related | torch.eye(n, device=pairs.device, dtype=torch.bool)).float()
        size = members.sum(1)
        weight = (size > 1).float() / size
        per_row = .5 * (_divergence(goals, members, size) + _divergence(counts, members, size))
        return ((per_row * weight).sum() / weight.sum().clamp_min(1.)).clamp(0., 1.)
