import torch
from torch.nn import functional as F
from .data import KINDS, RELATIONS
from .facts import FAMILIES


def balanced(values, valid, kinds):
    """Each present kind and field is equally represented; empty terms stay differentiable."""
    if values.ndim == 1:
        values, valid = values[:, None], valid[:, None]
    # Avoid synchronizing the GPU once per field and kind to test for empty groups.
    selected = torch.stack([valid & (kinds == i)[:, None] for i in range(len(KINDS))])
    counts = selected.sum(dim=1)
    means = (values * selected).sum(dim=1) / counts.clamp_min(1)
    present = counts > 0
    per_kind = means.sum(1) / present.sum(1).clamp_min(1)
    return safe_mean(per_kind, present.any(1))


def safe_mean(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def binary_balanced(values, valid, positive):
    masks = torch.stack((valid & positive, valid & ~positive))
    counts = masks.flatten(1).sum(1)
    means = (masks * values).flatten(1).sum(1) / counts.clamp_min(1)
    return safe_mean(means, counts > 0)


def approach_scores(task, z, data):
    rel = data["group"].new_full(
        data["group"].shape, RELATIONS.index("object_approach")
    )
    return task.link_score(z, data["pairs"], rel)


def sample_edges(g, eligible, maximum, seed, stratified=False):
    ids = eligible.nonzero().flatten().cpu()
    rng = torch.Generator().manual_seed(int(seed))
    if len(ids) > maximum:
        ids = ids[torch.randperm(len(ids), generator=rng)]
        if stratified:
            # Reserve up to half the budget uniformly across observed types.
            # Shuffling before grouping randomizes which types win a tiny budget.
            rel = g["rel"].cpu()[ids]
            quota = max(1, maximum // (2 * len(rel.unique())))
            reserved = torch.zeros(len(ids), dtype=torch.bool)
            for r in rel.unique():
                reserved[(rel == r).nonzero().flatten()[:quota]] = True
            ids = torch.cat([ids[reserved], ids[~reserved]])
        ids = ids[:maximum]
    return ids.to(g["rel"].device)


def loss(head, memory, t, weights, class_weights):
    g = t["local"]
    z = memory.node_embeddings
    indices = t["edges"]
    p = head.predict(z, g["edge"][:, indices])
    ce = F.cross_entropy(
        p["category"],
        g["label"],
        weight=class_weights,
        ignore_index=-1,
        reduction="none",
    )
    cosine = 1 - (p["semantic"] * F.normalize(g["text"].float(), dim=1)).sum(1)
    attributes = z.sum() * 0
    target = g["categorical"]
    attr_ce = F.cross_entropy(
        torch.stack(p["categorical"], dim=2), target, reduction="none"
    )
    attributes = balanced(attr_ce, target >= 2, g["kind"])
    terms = dict(
        category=balanced(ce, (g["label"] >= 0), g["kind"]),
        semantic=balanced(
            cosine, torch.ones_like(g["label"], dtype=torch.bool), g["kind"]
        ),
        numeric=balanced(
            F.smooth_l1_loss(p["x"], g["x"].float(), reduction="none"),
            g["valid"],
            g["kind"],
        ),
        validity=balanced(
            F.binary_cross_entropy_with_logits(
                p["valid"], g["valid"].float(), reduction="none"
            ),
            torch.ones_like(g["valid"]),
            g["kind"],
        ),
        attributes=attributes,
        kind=balanced(
            F.cross_entropy(p["kind"], g["kind"], reduction="none"),
            torch.ones_like(g["label"], dtype=torch.bool),
            g["kind"],
        ),
    )
    if indices.numel():
        terms["edge_type"] = F.cross_entropy(p["rel"], g["rel"][indices])
        error = F.smooth_l1_loss(
            p["relative"], g["e"][indices, :4].float(), reduction="none"
        )
        terms["relative"] = safe_mean(error, g["ev"][indices, :4])
    else:
        terms["edge_type"] = z.sum() * 0
        terms["relative"] = z.sum() * 0
    counts = dict(
        category=(g["label"] >= 0).sum(),
        semantic=len(z),
        numeric=g["valid"].sum(),
        validity=g["valid"].numel(),
        attributes=(g["categorical"] >= 2).sum(),
        kind=len(z),
        edge_type=len(indices),
        relative=g["ev"][indices, :4].sum(),
    )
    picks = t["region_sample"]
    (presence, logcount), topo = head.hierarchical(
        memory, t["region_pairs"]["pairs"][:, picks]
    )
    truth = t["region"]
    for key, value in [
        (
            "presence",
            F.binary_cross_entropy_with_logits(
                presence, truth["presence"].float(), reduction="none"
            ),
        ),
        (
            "count",
            F.smooth_l1_loss(logcount, truth["counts"].log1p(), reduction="none"),
        ),
    ]:
        mask = truth[key + "_valid"]
        terms["region_" + key] = binary_balanced(value, mask, truth["presence"])
        counts["region_" + key] = mask.sum()
    facts = t["facts"]
    q, answer = facts["questions"], facts["answers"]
    logits = head.facts(memory.region_content, q)
    errors = F.binary_cross_entropy_with_logits(
        logits, answer.float(), reduction="none"
    )
    masks = q[:, 1, None] == torch.arange(len(FAMILIES), device=q.device)
    losses = torch.stack([binary_balanced(errors, mask, answer) for mask in masks.T])
    terms["region_facts"] = safe_mean(losses, masks.any(0))
    counts["region_facts"] = len(answer)
    terms["region_pair"] = (
        F.cross_entropy(topo, t["region_pairs"]["bucket"][picks])
        if len(picks)
        else topo.sum() * 0
    )
    counts["region_pair"] = len(picks)
    for key, group in [("link", "random"), ("object_approach", "instance_pairs")]:
        data = t[group]
        scores = (
            approach_scores(head, z, data)
            if group == "instance_pairs"
            else head.link_score(z, data["pairs"], data["relation"])
        )
        positive = data["positive"]
        # Independent positive supervision rewards ALL valid approaches.
        terms[key] = binary_balanced(
            F.binary_cross_entropy_with_logits(
                scores, positive.float(), reduction="none"
            ),
            torch.ones_like(positive),
            positive,
        )
        counts[key] = len(scores)
    return sum(weights[k] * x for k, x in terms.items()), terms, counts, p
